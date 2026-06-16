# CMIR WISE 2026 Artifact

This repository contains a compact artifact for CMIR, a provenance-aware
intermediate representation for web-sourced egocentric manipulation data.

The release focuses on the core research object:

- `cmir/`: CMIR schema bindings and JSON Schema metadata.
- `pipeline/`: reference compiler utilities for occlusion completion,
  confidence-weighted IK, object-relative scoring, and replay-quality gating.
- `examples/`: a minimal synthetic demo that exercises the public API.
- `docs/`: artifact and dataset-use notes.

Large experiment runners, raw HOT3D/H2O files, intermediate caches, paper build
artifacts, and local analysis notebooks are not included. HOT3D and H2O remain
governed by their original dataset terms and must be obtained from their
respective maintainers.

## Install

```bash
python -m venv .venv
.venv\Scripts\python -m pip install -e .
```

On Unix-like systems, replace `.venv\Scripts\python` with `.venv/bin/python`.

## Minimal Demo

```bash
python examples/minimal_demo.py
```

Expected output is a small JSON summary with the CMIR sample id, uncertainty
tier, selected hypothesis score, replay status, and replay metrics.

## Repository Scope

This artifact is designed to make the representation and compiler interface
inspectable without redistributing restricted datasets or large generated result
caches. The paper reports aggregate results over controlled synthetic and
licensed real egocentric trajectories; this repository provides the core
implementation pattern and a runnable synthetic example.
