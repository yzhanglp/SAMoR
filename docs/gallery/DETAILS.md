# Example details

[Back to videos](README.md)

Commands below reproduce the motion arrays. The Blender previews are a separate visualization step: skeletons show the original predicted positions; generation meshes use position-to-rotation IK and the assets’ skin weights.

## Examples on real characters

Curated demonstrations: picked after viewing a few fixed runs (seed 0, default training seed `s42`), not an unbiased
evaluation. Each preview is drawn from the result file itself. Known limits: [REFERENCE.md](../../REFERENCE.md) §5.

### Generation

Y-Bot walk and Dog2 previews show frames 0–47 (1.6 s at 30 fps). The rest walk ending sinks; the dog’s last step moves both front feet together. Full outputs: [Y-Bot, 60 frames](media/rest_ybot_walk_full.mp4) · [Dog2, 64 frames](media/ff_dog2_walk_s0_full.mp4). Cropping changes only the preview; model outputs are unchanged. Meshes retain their original materials and UVs; Dog2 and Horse use the original image textures, while Y-Bot has material colors only.

| | prompt | generator, condition | notes |
|---|---|---|---|
| ![rest_ybot_walk](media/rest_ybot_walk.gif) | "An object walks forward." (60 f, 2.0 s) | `rest`; Mixamo Y-Bot (humanoid, rig seen in training); condition: the rig's rest (bind) pose | root travels 1.64 units; rig seen in training (Mixamo clips of UniML3D); prompt type common in training |
| ![rest_ybot_arm](media/rest_ybot_arm.gif) | "An object raises its right arm and then lowers it." (60 f, 2.0 s) | `rest`; Mixamo Y-Bot (humanoid, rig seen in training); condition: the rig's rest (bind) pose | root travels 0.2 units; rig seen in training |
| ![rest_horse_walk](media/rest_horse_walk.gif) | "An object walks forward." (60 f, 2.0 s) | `rest`; Truebones horse (species and rig seen in training); condition: the rig's rest (bind) pose | root travels 1.44 units; rig seen in training (Truebones horse clips of the UniML3D train split) |
| ![Dog walk](media/ff_dog2_walk_s0.gif) | "An object walks in place with its tail wagging." (64 f, 2.1 s) | `firstframe`; Truebones Dog2; a standing frame from another motion | Rig seen in training; generation seed 0. Selected from six candidate previews (three rigs × two seeds). |

Exact commands (each re-run with the installed package gives arrays identical to the result shown; the rig files come from
third-party assets and are not distributed):

- `rest_ybot_walk`: `samor generate --config rest --motion <Y-Bot motion>.npz --proc <Y-Bot proc>.npz --text "An object walks forward." --seconds 2 --seeds 0 --out rest_ybot_walk.npz`
- `rest_ybot_arm`: `samor generate --config rest --motion <Y-Bot motion>.npz --proc <Y-Bot proc>.npz --text "An object raises its right arm and then lowers it." --seconds 2 --seeds 0 --out rest_ybot_arm.npz`
- `rest_horse_walk`: `samor generate --config rest --motion <horse motion>.npz --proc <horse proc>.npz --text "An object walks forward." --seconds 2 --seeds 0 --out rest_horse_walk.npz`
- `ff_dog2_walk_s0`: `samor generate --config firstframe --rig-json dog2_first_frame.json --text "An object walks in place with its tail wagging." --frames 64 --seeds 0 --out ff_dog2_walk_s0.npz`

### Motion transfer: the paper's qualitative cases

The four cases of the paper's qualitative transfer figure, run through `samor transfer` (transfer S1 ep115) on the same source
clips and target skeletons. The paper figure did not record its checkpoint and could not be reproduced exactly from the
released files, so each row also shows the figure itself (source | paper output K = 8 | K = 1 baseline) as a reference.
The paper strips are preview-only: the missing component is the figure's checkpoint / producing script (and, for Wing Flap,
the exact target pose).

| release route | paper figure (reference) | case | notes |
|---|---|---|---|
| ![qual_run_human_to_chicken](media/qual_run_human_to_chicken.gif) | ![qual_run_human_to_chicken paper](media/qual_run_human_to_chicken_paper_figure.png) | Run: human motion clip (AMASS, SMPL-22 skeleton) → chicken (Truebones Zoo rig, 40 joints); target pose: frame 0 of a chicken walk clip (matches the figure's first output frame); 64 f at 20 fps | The chicken's legs step with the human's leg swing. Distance to the paper output 11.54 ×10⁻² (paper K = 1 vs K = 8: 20.23). |
| ![qual_dance_human_to_humanoid](media/qual_dance_human_to_humanoid.gif) | ![qual_dance_human_to_humanoid paper](media/qual_dance_human_to_humanoid_paper_figure.png) | Dance: human motion clip (AMASS, SMPL-22 skeleton) → humanoid Objaverse-XL character (34 joints); target pose: the figure's own stored target pose (arms horizontal); 64 f at 20 fps | Follows the arm raises of the source. Distance to the paper output 5.14 ×10⁻² (paper K = 1 vs K = 8: 13.7). |
| ![qual_tailwhip_crocodile_to_lion](media/qual_tailwhip_crocodile_to_lion.gif) | ![qual_tailwhip_crocodile_to_lion paper](media/qual_tailwhip_crocodile_to_lion_paper_figure.png) | Tail Whip: crocodile tail whip (Truebones Zoo, 38 joints) → lion (Truebones Zoo rig, 31 joints); target pose: frame 0 of a lion walk clip (matches the figure's first output frame); 64 f at 30 fps | The lion's body follows the crocodile's low, sweeping motion; it also turns during the clip (root moves 0.18). Distance to the paper output 11.46 ×10⁻² (paper K = 1 vs K = 8: 23.15). |
| ![qual_wingflap_eagle_to_human](media/qual_wingflap_eagle_to_human.gif) | ![qual_wingflap_eagle_to_human paper](media/qual_wingflap_eagle_to_human_paper_figure.png) | Wing Flap: eagle take-off (Truebones Zoo, 51 joints) → human (AMASS SMPL-22 skeleton, 22 joints); target pose: frame 0 of an AMASS standing clip (several AMASS standing poses match the figure equally well; the figure's exact one is not identified); 64 f at 30 fps | The arms flap with the eagle's wings. Distance to the paper output 5.83 ×10⁻² (paper K = 1 vs K = 8: 12.21). |

Exact commands (checkpoint `samor_firstframe_s1_ep115_rvq4_transfer.pth`, SHA-256 `bd772c6e…`; each re-run gives arrays identical to the
result shown; the JSON inputs come from AMASS / Truebones Zoo / Objaverse-XL and are not distributed):

- `qual_run_human_to_chicken`: `samor transfer --source qual_run_human_to_chicken_source.json --target qual_run_human_to_chicken_target.json --out qual_run_human_to_chicken.npz --preview qual_run_human_to_chicken.mp4`
- `qual_dance_human_to_humanoid`: `samor transfer --source qual_dance_human_to_humanoid_source.json --target qual_dance_human_to_humanoid_target.json --out qual_dance_human_to_humanoid.npz --preview qual_dance_human_to_humanoid.mp4`
- `qual_tailwhip_crocodile_to_lion`: `samor transfer --source qual_tailwhip_crocodile_to_lion_source.json --target qual_tailwhip_crocodile_to_lion_target.json --out qual_tailwhip_crocodile_to_lion.npz --preview qual_tailwhip_crocodile_to_lion.mp4`
- `qual_wingflap_eagle_to_human`: `samor transfer --source qual_wingflap_eagle_to_human_source.json --target qual_wingflap_eagle_to_human_target.json --out qual_wingflap_eagle_to_human.npz --preview qual_wingflap_eagle_to_human.mp4`

Displayed videos: `media/<id>.mp4` (uncropped walk outputs: `media/<id>_full.mp4`); result metadata (checkpoint SHA-256, prompt, seed): `media/<id>.json`.
