# Download and installation validation

**Passed on 2026-12-09 (Australia/Sydney).** Checks cover installation, inference and asset preparation; they are not a motion-quality benchmark.

## What was tested

- Fresh GitHub clone; the complete code manifest matched the uploaded files.
- All ten checkpoints downloaded from Hugging Face into a new directory: **10/10 size and SHA-256 checks passed**.
- Caption data downloaded from Hugging Face: checksum, schema, **61,386 unique IDs and 119,777 captions** verified.
- New Python 3.10.22 venv without system/user packages; dependencies installed from `requirements.txt`; `pip check` passed.
- Package installed from the downloaded code. Imports resolved to the venv's installed package, with no research-tree imports.
- Text and joint-name encoders downloaded on first use into an empty cache; their upstream SHA-256 hashes matched.
- Rest and first-frame generation, transfer API and CLI, previews, and both optional s43 checkpoint sets passed.
- Transfer API and CLI produced identical tokens and joint positions.
- All output arrays are finite; all videos decode completely and contain changing frames.

**Environment:** Ubuntu 24.04, NVIDIA L40S, PyTorch 2.4.1+cu121, torchvision 0.19.1, NumPy 1.24.4, open_clip 2.32.0,
OpenAI CLIP commit `dcba3cb`. `HF_HUB_DISABLE_XET=1` was used for downloads.

## Downloaded revisions

| Repository | Tested revision |
|---|---|
| GitHub code | File hashes in [RELEASE_MANIFEST.json](../RELEASE_MANIFEST.json) |
| HF weights | `ed569b911ddc2114a80c8da20ad994b63975525b` |
| HF captions | `f42c4bb3bad00377f00417486edb57b6e932a90f` |

Inference computation, dependencies and checkpoints remain unchanged.
Other platforms, CUDA versions, and quality on arbitrary user assets are outside this check.

## Results

Run the three commands in [Quick Start](../README.md#quick-start) to produce these procedural examples.

| Task | Motion shape (frames, joints, xyz) | Video | Motion | Metadata |
|---|---|---|---|---|
| Rest | 60 × 21 × 3 | [MP4](install-results/rest.mp4) | [NPZ](install-results/rest.npz) | [JSON](install-results/rest.json) |
| First-frame | 64 × 21 × 3 | [MP4](install-results/firstframe.mp4) | [NPZ](install-results/firstframe.npz) | [JSON](install-results/firstframe.json) |
| Transfer | 48 × 26 × 3 | [MP4](install-results/transfer.mp4) | [NPZ](install-results/transfer.npz) | [JSON](install-results/transfer.json) |

## Asset preparation

The preparation scripts were checked with Blender 4.0: a Y-Bot GLB, a Truebones Dog2 FBX and a procedural BVH.
The prepared GLB rig ran rest generation (60 frames); the FBX first frame ran first-frame generation (64 frames);
the prepared FBX motion transferred to the GLB skeleton (40 frames). All output arrays were finite and preview videos decoded fully.
These commands ran through the installed package from outside the source tree. Coordinate, hierarchy, resampling and
file-format checks can be run with `python -m unittest discover -s tests -v`.
