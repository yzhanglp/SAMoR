# SAMoR usage guide

[Back to Quick Start](../README.md#quick-start) · [Checkpoint reference](../REFERENCE.md)

## Generate

```python
import samor, samor.results

gen = samor.load_generator('rest', device='cuda')                        # variant='s43' for the second training seed
rig = gen.rig_from_arrays(bind_xyz, parents, joint_names)               # rest pose (J, 3); see "Preparing a skeleton"
out = gen.generate(rig, 'A person walks forward.', seconds=2, seed=0)   # 60 frames at 30 fps
samor.results.save('out/walk.npz', out, rig, gen)                       # arrays + a .json with checkpoints, text, length, seed

gen = samor.load_generator('firstframe', device='cuda')
rig = gen.rig_from_arrays(first_frame_xyz, parents, joint_names)        # first-frame pose (J, 3)
out = gen.generate(rig, 'A dog walks in place.', n_frames=64, seed=0)    # 16..64 frames
```

```bash
samor list                                                               # the two generators and their MaskT options
samor generate --config rest --rig-json my_rig.json --text "A person walks forward." --seconds 2 --seeds 0 1 --out out/walk.npz --preview out/walk.mp4
samor generate --config firstframe --rig-json my_pose.json --text "A dog walks in place." --frames 64 --out out/dog.npz
python examples/generate_rest.py --toy quadruped --text "An animal walks forward." --out results/quad.npz --preview results/quad.mp4
```

A rig JSON is `{"joint_names": [...], "parents": [...], "joints": [[x, y, z], ...]}` with joint 0 as the root (parent −1):
the rest pose for `rest`, the first-frame pose for `firstframe`. Training captions read "An object …"; other
phrasings such as "A person walks forward." are accepted but are further from the training text. Same inputs and seed give the same output on the same machine.

**Length.**

- `firstframe`: 16 to 64 frames (one window of its S1). Other lengths raise `LengthError`.
- `rest`: any whole number of frames (`seconds` must give a whole number of frames at 30 fps). Up to 64 frames are generated in
  one pass. Longer requests continue window by window (64-frame windows, 32-frame hop, earlier tokens kept) and are decoded
  with overlapping windows. This is continuation, not a validated length: most quality checks used 60–64 frames.
- Nothing is clipped, resampled or re-timed silently.

## Preparing a skeleton

[Convert GLB / FBX / BVH or joint arrays](DATA_PREPARATION.md) with the provided scripts.

Training data used one coordinate convention. The code converts **only** what is listed as automatic below; everything else is
up to you.

| | `rest` | `firstframe` / transfer |
|---|---|---|
| axes | Z up, character facing +Y, character right = +X | same |
| unit / scale | max \|rest joint − root\| = 0.94 (not metres) | same scale (set it from the character's rest pose; training range about 0.7–1.1) |
| root | **automatic:** the pose is shifted so the root (joint 0) is at the origin | root at x = y = 0; the root keeps its height |
| floor | not used (the root height is generated) | z = 0 is the ground of the clip; the pose may be off the ground |
| pose | the character's own rest / bind pose (T-pose, A-pose or an animal's rest pose) | any pose that starts the motion: standing, crouching, mid-stride or airborne |

For `firstframe`, the first frame is not required to stand on the floor: training clips put z = 0 at the lowest point of the
whole clip, so a jump or a gallop can start above the ground. A pose far from what the motion needs (for example a T-pose
for "a dog lies down") still makes the request harder; see [REFERENCE.md](../REFERENCE.md) §5.

Converting a Y-up asset that faces +Z (the glTF convention) and scaling it:

```python
import numpy as np
def to_samor(xyz_yup, rest_yup):                 # (..., 3) positions, Y up, facing +Z; joint 0 = root
    R = np.array([[-1, 0, 0], [0, 0, 1], [0, 1, 0]], float)   # x' = -x, y' = z, z' = y
    p, r = xyz_yup @ R.T, rest_yup @ R.T
    s = 0.94 / np.linalg.norm(r - r[0], axis=-1).max()        # scale from the rest pose
    return p * s, s                                            # divide outputs by s to return to your units
```

Then, for `firstframe` and transfer, move the root to x = y = 0 and the ground to z = 0 (`samor.transfer.prepare_motion` does
both for a clip). Joint names are embedded with CLIP; recognisable names (`LeftUpLeg`, `Spine`, `Tail1`, …) help, numbered
names (`joint_17`) carry no information.

## Motion transfer

```bash
samor verify-weights --transfer
python examples/transfer_toy.py --out results/toy_transfer.npz --preview results/toy_transfer.mp4     # asset-free run
samor transfer --source walk.json --target fox_pose.json --prepare --out out/fox_walk.npz --preview out/fox_walk.mp4
```

```python
import samor.transfer as T
tr = T.Transfer.load(device='cuda')
src = T.prepare_motion(world_xyz)                                # (T, J, 3) Z up -> root frozen at x = y = 0, ground z = 0
out = tr.transfer(src, src_parents, src_names, target_pose, tgt_parents, tgt_names)
out['positions']                                                 # (T, J_target, 3)
T.save('out/fox_walk.npz', out, fps=30)
```

- **Source file:** `{"joint_names", "parents", "positions": (T, J, 3), "fps"}` as JSON, or an `.npz` with the same arrays.
  16–64 frames. Longer clips: transfer 64-frame pieces separately (they are independent; seams are not smoothed).
- **Target file:** a rig JSON with one pose of the target character in the same convention (for example the first frame of
  one of its clips, or its rest pose standing on the ground). Its root height is where the output root stays.
- **What it does:** encode the source motion with S1 (conditioned on the source's first frame, joint names and graph), decode
  the tokens with S1 conditioned on the target pose, names and graph. No joint mapping, rotation copy or IK is involved; every
  output position is the decoder's prediction. There is no text, no sampling and no root trajectory.
- **Check:** `samor transfer` refuses a source whose root moves (use `--prepare`) and clips outside 16–64 frames.
- **Expect:** close similar body plans transfer best (human ↔ human with different joint counts). Across very different body
  plans the result is a plausible reinterpretation at best: limbs without a counterpart stay near the target pose.

## Outputs

Each result is `<name>.npz` plus `<name>.json` (config, checkpoint files and SHA-256, prompt, length, seed, encoders,
software versions; no machine paths). Read both with `samor.results.load(path)`.

| array | shape | meaning |
|---|---|---|
| `world` (`rest`) | (T, J, 3) | `body` + `root_path`: joint positions on a ground at z = 0 |
| `body`, `root_path` (`rest`) | (T, J, 3), (T, 3) | root-relative body; root x, y starting at (0, 0) and root height z |
| `positions` (`firstframe`, transfer) | (T, J, 3) | joint positions in the input pose's frame; the root stays in place |
| `tokens` | (T/4, slots, levels) | the generated tokens |
| `input_joints`, `parents`, `joint_names` | (J, 3), (J,), (J,) | the condition the result was made from |
| `source_*`, `target_anchor` (transfer) | | the transfer inputs |

`samor preview result.npz --out result.mp4` (or `.gif`, `--poster frame.png`) draws a stick-figure video: a 3D view and a side
view for generation; source | target pose | result for transfer. It needs `matplotlib` and, for MP4, `imageio-ffmpeg`.

## Troubleshooting

| message | cause and fix |
|---|---|
| `WeightNotFoundError: … file … not found` | the file is not in `SAMOR_WEIGHTS_DIR` / `weights_dir`; the message names the files the config needs |
| `ChecksumError` | the file is incomplete or a different file; download it again (`samor verify-weights` shows which) |
| `IncompatibleCheckpointError` | a file of the other generator, or the transfer S1, given to a generator (or the reverse); every failed check is listed |
| `LengthError` | a length outside the supported range or not a whole number of frames |
| open_clip / Hugging Face errors on the first run | no network or a stalled download: see *Encoders* above (`HF_HUB_DISABLE_XET=1`, manual files, `HF_HUB_OFFLINE=1`) |
| `ImportError: … imageio-ffmpeg` | only previews need it; `pip install imageio-ffmpeg`, or write a `.gif` |
| a figure that floats, sinks or is tiny / huge | the input is not in the convention above (axes, scale 0.94, root at x = y = 0, ground at z = 0) |

## Re-encoding and S2 training

Token-cache encoders and MaskT / ResT trainers reproduce the recipes of the released generator checkpoints:
`samor encode-firstframe`, `samor encode-rest`, `samor train-firstframe`, `samor train-rest` (templates in
`samor/configs/train/`; details in [REFERENCE.md](../REFERENCE.md) §2). They need UniML3D-format data, which is not distributed. The [input preparation scripts](DATA_PREPARATION.md) cover inference. The complete training-data pipeline, S1 training,
the paper's HumanML3D branch and its evaluations, IK and skinning are not included.


## Encoder downloads and offline use

**Encoders.** The first run downloads two pretrained text encoders: open_clip `ViT-L-14` / `laion2b_s32b_b82k` for prompts
(1.71 GB, from Hugging Face) and OpenAI CLIP `ViT-B/32` for joint names (338 MB). Transfer needs only the second one.

- `SAMOR_ENCODER_CACHE=/path/to/encoder_cache` keeps both in one directory (`open_clip/`, `clip/`, `huggingface/`).
  Otherwise the libraries' default caches are used.
- A stalled Hugging Face download usually works with `HF_HUB_DISABLE_XET=1` (plain HTTPS).
- Offline machines: download `open_clip_pytorch_model.bin`
  (https://huggingface.co/laion/CLIP-ViT-L-14-laion2B-s32B-b82K/resolve/main/open_clip_pytorch_model.bin) to
  `<cache>/open_clip/` and `ViT-B-32.pt` (URL in the `clip` package) to `<cache>/clip/`, or copy a filled cache, and set
  `HF_HUB_OFFLINE=1`. Both files are SHA-256 checked before use (hashes in `THIRD_PARTY_NOTICES.md`).


## Reproducible downloads

```bash
python tools/download_weights.py --bundle default --out weights --revision ed569b911ddc2114a80c8da20ad994b63975525b
```

`--variant s43` selects the alternative MaskT training seed. `--bundle all` fetches all ten checkpoints (2.73 GB),
including the optional paper reconstruction S1. This reference S1 is not used by generation or transfer.
Every download is checked against [WEIGHTS_MANIFEST.json](../WEIGHTS_MANIFEST.json).

If your home directory is full, set `PIP_CACHE_DIR` and `SAMOR_ENCODER_CACHE` to writable directories with enough space.
