# AGENTROPOLIS backend integration

This fork keeps Imagination Studio as one film engine serving multiple AGENTROPOLIS consumers.

## Boundary

```text
CREATOR CORE / HERMES / ROMRIOT
        -> Studio MCP or HTTP API
        -> Studio queue + memory guard
        -> render backend adapter
        -> model/runtime
        -> Library
        -> receipt / artifact reference
```

The Studio remains the queue, production state, MCP/API surface and Library. Backends are replaceable execution adapters.

## Backend contract

`app/render_backends.py` defines three initial names:

- `native` - existing Studio platform behavior; default.
- `tensorfold` - explicit alias for the existing TensorFold/CUDA/Metal path.
- `rocm` - AMD Linux lane, fail-closed until individual workloads are qualified.

A backend may prepare a command and its child environment. It may not bypass the queue, memory guard, access controls or job state.

## ROCm qualification

ROCm is not enabled globally by adding an adapter. Individual Studio workloads must first be demonstrated on AMD hardware.

Required gates:

1. Linux host with supported ROCm runtime.
2. Model and dependency licences reviewed.
3. ROCm-compatible Python/runtime environment built.
4. One workload passes deterministic smoke fixtures.
5. Memory peak measured.
6. Output quality compared against the existing supported backend.
7. Failure/cancellation leaves no orphan GPU processes.
8. Only then add the job kind to `STUDIO_ROCM_KINDS`.

Example development environment:

```bash
export STUDIO_RENDER_BACKEND=rocm
export STUDIO_ROCM_KINDS=video
export HIP_VISIBLE_DEVICES=0
export STUDIO_ROCM_PYTHON=/path/to/rocm/venv/bin/python
```

The adapter propagates approved ROCm variables including `HIP_VISIBLE_DEVICES`, `ROCR_VISIBLE_DEVICES`, `HSA_OVERRIDE_GFX_VERSION`, `PYTORCH_ROCM_ARCH`, `ROCM_PATH` and `HIP_PATH`.

## AMD credit test packet

A real AMD run is still required before any workload is called supported. Record:

- GPU model
- ROCm version
- driver/kernel
- Python and framework versions
- model/revision
- job kind and parameters
- cold/warm start
- peak VRAM
- wall time
- output hash
- comparison artifact
- cancellation result
- receipt ID

Do not treat an import test or a successful `rocminfo` call as model qualification.

## Consumer roles

- CREATOR CORE compiles film intent and submits jobs.
- Film District consumes production state and approved Library items.
- ROMRIOT requests cinematics and media assets; gameplay/runtime stays in the Gaming/World stack.
- Model Forge may supply model routing/qualification data but does not own Studio's production queue.
