# Third-party notices

SAMoR code is released under MIT, checkpoints under CC BY-NC 4.0, and caption metadata under CC BY 4.0.
These licenses cover the authors' respective contributions, not third-party materials. The following notices preserve upstream attribution and terms.

## Python dependencies (installed separately, not included)

Versions are those of the tested fresh install (`requirements.txt`); licences are taken from the installed package metadata.

| package | version tested | licence |
|---|---|---|
| torch / torchvision | 2.4.1 / 0.19.1 | BSD-3 / BSD |
| numpy | 1.24.4 | BSD-3-Clause |
| einops | 0.8.1 | MIT |
| open_clip_torch (pulls huggingface-hub, timm, safetensors) | 2.32.0 | MIT (dependencies: Apache-2.0) |
| OpenAI CLIP (`clip`, GitHub commit `dcba3cb`) | 1.0 | MIT (LICENSE file, Copyright (c) 2021 OpenAI) |
| ftfy, regex, tqdm, packaging (tokenizer / CLIP dependencies) | 6.3.1, 2026.9.29, 4.70.1, 26.4 | Apache-2.0; Apache-2.0 AND CNRI-Python; MPL-2.0 AND MIT; Apache-2.0 OR BSD-2-Clause |
| matplotlib (optional, `samor preview`) | 3.10.9 | Matplotlib licence (PSF-based) |
| imageio-ffmpeg (optional, `samor preview` MP4) | 0.8.2 | BSD-2-Clause; it downloads/ships an ffmpeg binary that carries its own (L)GPL terms |

**Pretrained encoder weights** (downloaded at run time, not included):

| weights | source | file SHA-256 |
|---|---|---|
| open_clip `ViT-L-14` / `laion2b_s32b_b82k` | Hugging Face `laion/CLIP-ViT-L-14-laion2B-s32B-b82K`, `open_clip_pytorch_model.bin` | `5ddb47339f44e4fd9cace3d3960d38af1b51a25857440cfae90afc44706d7e2b` |
| OpenAI CLIP `ViT-B/32` | `openaipublic.azureedge.net` (the URL in the `clip` package) | `40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af` |

Check the upstream terms of those weights.

## Data the released checkpoints were trained on (none of it is included)

| source | used by | terms recorded locally |
|---|---|---|
| UniML3D (UniMate): Objaverse-XL and Mixamo motions, captions, joint labels | both generators (`rest`, `firstframe`) | dataset card: `license: other`, "mixed per source"; UniML3D's own captions, joint labels and index tables under ODC-BY 1.0 |
| Truebones ZOO (rebuilt from a licensed pack with the UniMate pipeline) | both generators | commercial library; may not be redistributed |
| MANN dog motion capture (AI4Animation, SIGGRAPH 2018) | rest MaskT NEW | CC BY-NC 4.0 (as recorded when the data were added) |
| Mixamo | via UniML3D | Adobe's Mixamo terms |
| Paper data: Objaverse-XL characters, AMASS, Truebones Zoo | first-frame S1 ep83 (the tokenizer of `firstframe`) and the transfer S1 ep115 | Objaverse-XL: each object keeps its own licence; AMASS and Truebones keep their own terms (not reviewed here) |

The checkpoint license does not override any upstream rights or terms. Raw data from these sources are not redistributed.

## Example previews (`docs/media/`)

`docs/media/toy_*.gif` shows procedural stick figures defined in `examples/`.
`docs/media/teaser.gif` is the authors' SAMoR teaser from https://yzhanglp.com/assets/images/samor.gif.
`docs/gallery/` contains rendered research previews and paper figure panels, using Mixamo, Truebones Zoo, AMASS and
Objaverse-XL characters as identified in the gallery. These media do not include the raw source assets and are not covered
by the code's MIT license. Original assets retain their own terms.

## Released caption file (`dataset/`)

The file contains only Objaverse-XL ids and caption text written by the SAMoR authors with Google Gemini Flash.

- **Objects.** Each referenced Objaverse-XL object keeps its own licence.
- **Captions.** Released by the authors under CC BY 4.0, to the extent of their rights; source asset licenses are unchanged.

## Code copied from the project's research repository

The files under `samor/` come from the project's own research repository (see `REFERENCE.md`); they are not third-party
code. The released code is licensed under MIT; this does not relicense dependencies.
