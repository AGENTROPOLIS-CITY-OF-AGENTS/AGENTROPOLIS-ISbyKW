"""Backend-neutral render execution adapters for Imagination Studio.

The Studio owns the queue, memory admission, API, MCP surface and Library. A
render backend only prepares an already-approved command for one execution
environment. Backends do not grant authority or bypass the Studio queue.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import sys
from typing import Mapping, Sequence


class BackendUnavailable(RuntimeError):
    """Raised when a requested backend cannot safely execute the job."""


@dataclass(frozen=True)
class PreparedExecution:
    backend: str
    command: list[str]
    env: dict[str, str]


class RenderBackend:
    """Minimal backend contract. Implementations must fail closed."""

    name = "base"

    def prepare(
        self,
        *,
        job: Mapping[str, object],
        command: Sequence[str],
        env: Mapping[str, str],
    ) -> PreparedExecution:
        raise NotImplementedError


class NativeBackend(RenderBackend):
    """Preserves the Studio's existing platform/TensorFold execution path."""

    name = "native"

    def prepare(self, *, job, command, env) -> PreparedExecution:
        return PreparedExecution(self.name, list(command), dict(env))


class TensorFoldBackend(NativeBackend):
    """Explicit alias for the existing CUDA/Metal/TensorFold path."""

    name = "tensorfold"


class RocmBackend(RenderBackend):
    """ROCm execution lane for model-specific workloads that have been qualified.

    The adapter intentionally does not claim all Studio models are ROCm-ready.
    A workload must be listed in STUDIO_ROCM_KINDS before execution. This lets
    the team port and verify models one family at a time on AMD hardware.
    """

    name = "rocm"

    def __init__(
        self,
        *,
        platform_name: str | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        self.platform_name = platform_name or sys.platform
        self.environ = dict(os.environ if environ is None else environ)

    def prepare(self, *, job, command, env) -> PreparedExecution:
        if self.platform_name != "linux":
            raise BackendUnavailable("ROCm backend is supported on Linux only.")

        kind = str(job.get("kind") or "")
        allowed = {
            item.strip()
            for item in self.environ.get("STUDIO_ROCM_KINDS", "").split(",")
            if item.strip()
        }
        if not kind or kind not in allowed:
            raise BackendUnavailable(
                f"ROCm workload '{kind or 'unknown'}' is not qualified. "
                "Add it to STUDIO_ROCM_KINDS only after AMD hardware validation."
            )

        if not self._runtime_present():
            raise BackendUnavailable(
                "ROCm runtime was not detected. Install/activate ROCm and verify "
                "rocminfo or rocm-smi before enabling the backend."
            )

        prepared = list(command)
        rocm_python = self.environ.get("STUDIO_ROCM_PYTHON", "").strip()
        if rocm_python and prepared and self._looks_like_python(prepared[0]):
            py = Path(rocm_python).expanduser()
            if not py.exists():
                raise BackendUnavailable(f"STUDIO_ROCM_PYTHON does not exist: {py}")
            prepared[0] = str(py)

        child_env = dict(env)
        child_env["STUDIO_RENDER_BACKEND"] = "rocm"

        for key in (
            "HIP_VISIBLE_DEVICES",
            "ROCR_VISIBLE_DEVICES",
            "HSA_OVERRIDE_GFX_VERSION",
            "PYTORCH_ROCM_ARCH",
            "ROCM_PATH",
            "HIP_PATH",
        ):
            value = self.environ.get(key)
            if value:
                child_env[key] = value

        return PreparedExecution(self.name, prepared, child_env)

    def _runtime_present(self) -> bool:
        if self.environ.get("STUDIO_ROCM_ASSUME_AVAILABLE") == "1":
            return True
        return bool(
            shutil.which("rocminfo")
            or shutil.which("rocm-smi")
            or Path(self.environ.get("ROCM_PATH", "/opt/rocm")).exists()
        )

    @staticmethod
    def _looks_like_python(executable: str) -> bool:
        name = Path(executable).name.lower()
        return name.startswith("python") or Path(executable) == Path(sys.executable)


_BACKENDS: dict[str, RenderBackend] = {
    "native": NativeBackend(),
    "tensorfold": TensorFoldBackend(),
}


def backend_name(job: Mapping[str, object]) -> str:
    """Select the requested backend without granting execution authority."""

    params = job.get("params")
    if isinstance(params, Mapping):
        requested = params.get("backend")
        if isinstance(requested, str) and requested.strip():
            return requested.strip().lower()
    return os.environ.get("STUDIO_RENDER_BACKEND", "native").strip().lower() or "native"


def prepare(
    job: Mapping[str, object],
    command: Sequence[str],
    env: Mapping[str, str],
) -> PreparedExecution:
    """Prepare one queued Studio command through a bounded backend adapter."""

    name = backend_name(job)
    backend = RocmBackend() if name == "rocm" else _BACKENDS.get(name)
    if backend is None:
        raise BackendUnavailable(f"Unknown render backend: {name}")
    return backend.prepare(job=job, command=command, env=env)
