from __future__ import annotations

import pytest

from app import render_backends


def test_native_backend_preserves_existing_command_and_environment():
    job = {"kind": "video", "params": {}}
    result = render_backends.NativeBackend().prepare(
        job=job,
        command=["python3", "h3_generate.py"],
        env={"A": "1"},
    )
    assert result.backend == "native"
    assert result.command == ["python3", "h3_generate.py"]
    assert result.env == {"A": "1"}


def test_tensorfold_backend_is_explicit_alias_for_existing_path():
    result = render_backends.TensorFoldBackend().prepare(
        job={"kind": "video", "params": {}},
        command=["engine", "--run"],
        env={},
    )
    assert result.backend == "tensorfold"
    assert result.command == ["engine", "--run"]


def test_rocm_fails_closed_until_workload_is_qualified():
    backend = render_backends.RocmBackend(
        platform_name="linux",
        environ={"STUDIO_ROCM_ASSUME_AVAILABLE": "1"},
    )
    with pytest.raises(render_backends.BackendUnavailable, match="not qualified"):
        backend.prepare(
            job={"kind": "video", "params": {}},
            command=["python3", "h3_generate.py"],
            env={},
        )


def test_rocm_prepares_only_allowlisted_workload():
    backend = render_backends.RocmBackend(
        platform_name="linux",
        environ={
            "STUDIO_ROCM_ASSUME_AVAILABLE": "1",
            "STUDIO_ROCM_KINDS": "video,scout",
            "HIP_VISIBLE_DEVICES": "0",
        },
    )
    result = backend.prepare(
        job={"kind": "video", "params": {}},
        command=["python3", "h3_generate.py"],
        env={"BASE": "1"},
    )
    assert result.backend == "rocm"
    assert result.command == ["python3", "h3_generate.py"]
    assert result.env["STUDIO_RENDER_BACKEND"] == "rocm"
    assert result.env["HIP_VISIBLE_DEVICES"] == "0"
    assert result.env["BASE"] == "1"


def test_unknown_backend_is_rejected(monkeypatch):
    monkeypatch.setenv("STUDIO_RENDER_BACKEND", "mystery")
    with pytest.raises(render_backends.BackendUnavailable, match="Unknown"):
        render_backends.prepare(
            {"kind": "video", "params": {}},
            ["python3", "h3_generate.py"],
            {},
        )
