# Use your own character

Prepare a skeleton once, then use it for generation or motion transfer. No caption dataset is needed for inference.

## From GLB, GLTF, FBX or BVH

Run from the repository root with **Blender 4.0** (tested version):

```bash
blender --background --python tools/prepare_asset.py -- \
  --input character.glb --rest-only --forward=-Y --out inputs/character

samor generate --config rest --rig-json inputs/character/rest.json \
  --text "An object walks forward." --seconds 2 \
  --out results/walk.npz --preview results/walk.mp4
```

`--up` and `--forward` describe the character **after Blender imports it**. Defaults are Z up and +Y forward.
A glTF character facing +Z commonly faces −Y after import; use `--forward=-Y` for that case.
For other orientations, set the axes explicitly. The tool scales the bind pose to SAMoR's convention.

For an animated asset, omit `--rest-only`:

```bash
blender --background --python tools/prepare_asset.py -- \
  --input animal.fbx --root Hips --forward Y --out inputs/animal

samor generate --config firstframe --rig-json inputs/animal/firstframe.json \
  --text "An object walks in place." --frames 64 \
  --out results/animal.npz --preview results/animal.mp4
```

Replace `Hips` with the character's anatomical root (usually pelvis/hips), not a scene or control root.
Omit `--root` if the asset already has a single suitable root. The script reports available roots or actions when a choice is needed.
Use `--armature NAME` or `--action NAME` for assets containing several. Only the selected root's descendants are exported;
rigs above 72 joints need to be simplified first. Bone names are kept for joint-name conditioning.

`--start` / `--end` select a source-frame range. Animation is evaluated at 30 fps.
`--anchor-frame` chooses the first-frame condition within that sampled clip (default 0).
The whole selected clip sets the ground after root translation is removed; `--ground` overrides it in imported Blender units.
Without animation, `firstframe.json` contains the grounded bind pose, which may be unsuitable for the requested action.

## From joint arrays

Save `.npz` or JSON with:

| Field | Shape | Meaning |
|---|---|---|
| `rest_joints` | `(J, 3)` | World-space bind/rest joint positions, required for scale |
| `parents` | `(J,)` | Parent indices; one root marked −1 or self |
| `joint_names` | `(J,)` | Unique joint names |
| `positions` | `(T, J, 3)` | Optional **world-space** animated joint positions |
| `fps` | scalar | Source motion frame rate; default 30 |

```bash
samor prepare --input character.npz --up Y --forward Z --out inputs/character
```

The joint order must match across arrays. The tool puts the root first, reorders parent indices, rotates axes,
normalises scale from the bind pose, and resamples motion to 30 fps by linear interpolation.
Root-relative arrays must first be converted to world positions; they are not detected automatically.

## Outputs

| File | Use |
|---|---|
| `rest.json` | `samor generate --config rest --rig-json ...` |
| `firstframe.json` | First-frame generation or `samor transfer --target ...` |
| `motion.npz` | Root-fixed motion for `samor transfer --source ...` (animated inputs only) |
| `prepare.json` | Applied axes, scale, joint order, ground and sampling metadata |

Transfer accepts **16–64 frames**. Select a short source range during asset conversion, then run:

```bash
samor transfer --source inputs/source/motion.npz --target inputs/target/firstframe.json \
  --out results/transfer.npz --preview results/transfer.mp4
```

These files are inference inputs. They do not include mesh skinning, training captions, cached text embeddings or
train/test lists, and are not the `R_bindrest` training-cache format.
