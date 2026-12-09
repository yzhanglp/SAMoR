# SAMoR reference: checkpoints, provenance and known limits

This file is the detailed companion to `README.md`. Every statement below comes from one of these sources:

- the checkpoints themselves: SHA-256, embedded configs and strict loading;
- the data lists the checkpoints were trained on;
- the checks run for this release.

## 1. Checkpoint catalogue

The full SHA-256 values are in `WEIGHTS_MANIFEST.json`.

| id | file | SHA-256 (prefix) | MB | generator / role | what it is |
|---|---|---|---|---|---|
| `rest_s1` | `samor_rest_s1_tokenizer.pth` | `a5ba7a9fcee3` | 177 | `rest` / tokenizer | rest S1: 8 body slots + 1 root slot |
| `rest_resT_B1` | `samor_rest_resT_B1_step8000.pth` | `f09e84a835b7` | 208 | `rest` / ResT | rest ResT B1 (tied head), step 8000 |
| `rest_maskT_NEW_s42` | `samor_rest_maskT_NEW_s42_step25000.pth` | `44066002b676` | 200 | `rest` / MaskT | rest MaskT NEW, training seed 42 (default) |
| `rest_maskT_NEW_s43` | `samor_rest_maskT_NEW_s43_step25000.pth` | `6d71c815fef4` | 200 | `rest` / MaskT | rest MaskT NEW, training seed 43 |
| `ff_s1_ep83` | `samor_firstframe_s1_ep83.pth` | `48affca14521` | 451 | `firstframe` / tokenizer | first-frame S1, epoch 83 |
| `ff_updated_resT_s42` | `samor_firstframe_updated_v2_resT_s42_step8000.pth` | `c94eb12cc84f` | 202 | `firstframe` / ResT | first-frame ResT (tied head), step 8000 |
| `ff_r33_expo_maskT_s42` | `samor_firstframe_r33_expo_maskT_s42_step6000.pth` | `90ccce06a0e6` | 198 | `firstframe` / MaskT | first-frame MaskT EXPO, training seed 42 (default) |
| `ff_r33_expo_maskT_s43` | `samor_firstframe_r33_expo_maskT_s43_step6000.pth` | `e715e136ed65` | 198 | `firstframe` / MaskT | first-frame MaskT EXPO, training seed 43 |
| `ff_s1_ep85_recon_table` | `samor_firstframe_s1_ep85_recon_table.pth` | `8ad64e54796b` | 451 | reference only | the paper's reconstruction-table S1 (epoch 85); not a generator tokenizer |
| `ff_s1_ep115_rvq4_transfer` | `samor_firstframe_s1_ep115_rvq4_transfer.pth` | `bd772c6e6ec3` | 447 | transfer only | transfer S1 with 4 RVQ levels (epoch 115): used by `samor.transfer`; not a generator tokenizer |

The eight generator files total 1,833,959,093 bytes. The transfer S1 (447,160,349 bytes) is needed only for transfer. The
reference-only reconstruction-table S1 is not used by anything and is never required.

How the files of each generator are paired:

- **Registry.** Every file is identified by its SHA-256. A config accepts only its own tokenizer, ResT and MaskT
  options.
- **First-frame S2 files.** The MaskT and ResT embed the SHA-256 of the ep83 file.
- **Rest S2 files.** The ResT embeds the fingerprint of the rest S1 (a SHA-256 over its state and config). The MaskT
  is paired through its registry entry.
- **Loading.** Every file loads strictly, and its slot layout, root vocabulary, RVQ depth and codebook size are checked
  against the tokenizer first.
- **Weights.** Every MaskT and ResT file holds the online (non-EMA) weights.

## 2. Training scope

| config | S1 | MaskT | ResT |
|---|---|---|---|
| `rest` | 7,899 UniML3D Objaverse-XL train clips with a verified bind pose | 10,519 UniML3D train clips (Objaverse-XL 7,899, Mixamo 1,741, Truebones 879) + 177 MANN dog clips; 25k steps | the 10,519 UniML3D train clips; 8k steps |
| `firstframe` | paper training split: 81,280 listed motions (Objaverse-XL 67,646, of which 3,810 are Objaverse 1.0 objects; AMASS 12,695; Truebones Zoo 939) | 9,360 windows of 64 frames from 7,099 of the 10,519 UniML3D train clips (Objaverse-XL 5,701, Mixamo 926, Truebones 472) for 10k steps, then 6k more steps in which 6 of every 32 samples came from 187 verified single-gait quadruped clips | the same 9,360 windows; 8k steps |

| transfer (S1 only) | the same paper training split and losses as the ep85 reconstruction-table S1; 4 RVQ levels with quantize dropout 0.2 (the paper appendix's "SAMoR-R4"); epoch 115 | — | — |

Notes on the data sources:

- **UniML3D** is the dataset of UniMate (Hugging Face `Linzhan/UniML3D`, revision `d0f19d94`). It was converted to the
  conventions above, and every check in the conversion report passed.
- **Rest pose.** The UniML3D "T-pose" is each asset's own glTF bind pose, brought to a common facing, centre, scale and
  ground.
  - 42 Objaverse-XL clips (16 rigs) were excluded, because their stored rest pose did not match the bind pose in the
    source file.
  - The Mixamo bind poses could not be checked against raw Mixamo files.
- **Truebones.** The Truebones motions were rebuilt with the UniMate pipeline from a licensed Truebones pack, because
  UniML3D withholds them. This reproduced all 1,021 released clip ids.
- **Splits.** Train, val and test are grouped by rig, Mixamo motion family and cross-rig motion duplicates. Val and test
  were not used for training.
- **Paper data.** The paper's data (Objaverse-XL with Gemini captions, AMASS and Truebones Zoo) are a different corpus
  from UniML3D. Only the first-frame S1 (ep83) was trained on them. Their Objaverse-XL captions are released as
  `DATASET.md` describes.

## 3. Paper ↔ checkpoint crosswalk

The paper is the NeurIPS 2026 submission and its arXiv source. Nothing here changes the paper.

| paper result | checkpoint | how it is linked |
|---|---|---|
| Dataset statistics, OXL and Zoo rows (OXL 67,646 / 3,528; Zoo 939 / 110) | `ff_s1_ep83` and the other paper-era first-frame checkpoints | the counts equal the training and validation lists stored in these checkpoints' configs |
| Cross-topology reconstruction, "SAMoR (full)" | `ff_s1_ep85_recon_table` (epoch 85, `8ad64e54…`) | earlier audit of the evaluation files |
| Ablation and baseline rows, name-dropout sweep | not in this release | — |
| HumanML3D benchmark (SAMoR-H3D) | separate 263-D branch, not in this release | the loader rejects 263-D tokenizers |
| Mixamo paired transfer (added after review) | `ff_s1_ep115_rvq4_transfer` (4 RVQ levels) | evaluation files of that experiment; recomputed through `samor.transfer` within 2 % (§6.4) |
| Qualitative transfer figure (Run, Dance, Tail Whip, Wing Flap) | not recorded | the stored figure outputs carry no checkpoint record; none of the six first-frame S1 checkpoints of that period reproduces them with the original transfer code. The four cases re-run with `samor transfer` are shown as examples, next to the figure |
| Text-to-motion figures (qualitative) | earlier first-frame S2 checkpoints, kept in the authors' archive | not part of this release |

The two released generators are newer than the paper. The paper does not evaluate them, and no paper number depends on them.

**Paper text vs the released S2 code.** The paper's appendix describes a different first-frame Stage 2 from the released one:

| | paper appendix | released generators (`rest`, `firstframe`) |
|---|---|---|
| condition | first frame | first frame (`firstframe`) / aligned rest pose (`rest`) |
| body and root slots | 8 / none | 8 / none (`firstframe`), 8 / 1 (`rest`) |
| MaskT / ResT layers | 12 / 4 | 8 / 8 |
| text input | cross-attention in every layer | an extra text "frame" read by temporal self-attention |
| attention | over the (T/4)×K grid | factorised: across parts within a frame, then across time within a part |
| sampler | 18 steps, cosine schedule, CFG 4, null drops text and skeleton | 10 steps, linear, CFG 3 (null = text zeroed), ResT without CFG |

Two parts of the released recipe are not stored in the weights:

- the sqrt(512) token-embedding scale of the MaskT;
- the ResT output head tied to the code embeddings.

`samor.models.variants` restores both. If you load the weights into the base class instead, the strict load succeeds,
but the model computes a different function. Some configs contain `text_cond_mode='adaln'`; the model class ignores this
field, and the weights have no AdaLN parameters.

## 4. Sampler settings (both generators)

| | setting |
|---|---|
| text feature | open_clip ViT-L-14 (laion2b_s32b_b82k) pooled, L2-normalised, computed on CPU |
| joint names | CLIP ViT-B/32 of cleaned names; "known" = recognised by the name canonicaliser |
| level 0 | 10 MaskGIT steps, linear schedule, confidence order, top-k 0.9 (52 of 512 logits) |
| guidance | CFG 3, null = text zeroed |
| levels 1–5 | ResT per 16-token chunk, no CFG, own generator seeded 0 |
| skeleton graph | 8 kinematic-chain edge types |
| frame rate | 30 fps |
| `rest`, over 64 frames | overlapping 64-frame windows (hop 32), earlier tokens kept |

**Reproducibility:**

- **Tokens.** With equal seeds, tokens are bit-identical to the research pipelines on CUDA.
- **Decoded joints.** These can differ by up to about 3e-4 between processes, because cuDNN may choose TF32
  convolutions. Set `torch.backends.cudnn.allow_tf32 = False` for bitwise-stable fp32 decoding.
- **CPU runs.** These give different samples, which are still deterministic.

## 5. Known limits

- **`firstframe`.**
  - *Own first frame and own length.* The test started from a run or gallop clip's own first frame and asked for that
    clip's own length. The generator then reproduces the running motion of training clips: 45 of 50 and 43 of 50
    generations passed a gait check, for the two training seeds. These results are training data reproduced almost
    identically across generation seeds; they are not evidence of general running.
  - *Unseen clips.* On two Deer clips that were not trained on, it passed 0 of 10 and 6 of 10.
  - *Other requests on the same training clips.* The gait check passes much less often than the 0.90 / 0.86 above
    (values for the two training seeds):

    | request | pass rate |
    |---|---|
    | 8 frames longer than the clip | 0.20 / 0.24 |
    | 8 frames shorter | 0.56 / 0.56 |
    | 64 frames | 0.14 / 0.08 |
    | start from frame 6, 8 or 10 of the clip | 0.22 to 0.44 |
    | start from a standing pose | 0.00 / 0.15 |
  - *Where the failure comes from.* The failure is already in the masked transformer's first prediction. It does not
    come from the sampler, the decoder or the ResT.
- **`rest`.**
  - Feet still slide.
  - The frozen rest S1 cannot represent snake-like travelling waves.
- **Both generators.**
  - Outputs are joint positions only. Rotations and meshes need a separate IK and skinning step, which is not included.
  - Most behaviour checks during development used training rigs and captions.
  - The two generators were never evaluated in one shared protocol, so this release makes no claim that one is better
    than the other.
- **Requested length.**
  - `firstframe`: limited to 16–64 frames, the range checked for the frozen ep83 S1, which was trained on 64-frame
    windows. Outside that range its reconstruction error grows quickly.
  - `rest`: requests longer than 64 frames are generated as overlapping 64-frame windows (hop 32 frames). The training
    clips were 16 to 200 frames long. Window continuation works at any length, but quality at long lengths was not
    validated: most checks used 60–64 frames.
- **Input convention.** Only the root shift of the `rest` pose is automatic. Axes, scale and (for `firstframe` and
  transfer) the root's horizontal position and the ground are the caller's responsibility (README, "Preparing a skeleton").
  Inputs outside the training convention are not rejected; they give out-of-distribution results.
- **Transfer.**
  - One S1 window: 16–64 frames. Longer clips must be split; the pieces are transferred independently and their seams are
    not smoothed. No root trajectory is produced.
  - The paper's Mixamo paired evaluation gave the decoder the target character's own first frame of the same clip as the
    target pose. With an unrelated target pose, quality was not measured.
  - Between very different body plans (for example a bird and a human), limbs without a counterpart stay near the target
    pose. This was seen in the curated examples and was not measured.
  - The paper's qualitative transfer figure cannot be regenerated exactly (its checkpoint is not recorded, §3). Re-running
    its four cases with `samor transfer` gives outputs 0.4–0.6 times as far from the figure (mean root-relative joint distance
    5–12 ×10⁻²) as the figure's own K = 1 baseline is (12–23 ×10⁻²).
  - Joint names are embedded with CLIP on the CPU. The paper's evaluation embedded them on a GPU in another software
    environment; the embeddings differ by up to 7e-4, which changes a few tokens on some clips and moves the recomputed
    Mixamo paired-transfer numbers by up to 2 % (§6.4).

## 6. Verification of this release

### 6.1 Fresh installation (the recipe in `README.md`)

The full fresh-install test ran on the previous revision of this release. That revision had the same code for
both generators and offered one more, since-removed config.

**Environment.**

- The test machine:
  - Ubuntu 24.04.5 (x86-64), one NVIDIA L40S, driver 595.91.07;
  - a new Python 3.10.22 virtual environment, without system or user site-packages;
  - PyTorch 2.4.1+cu121, torchvision 0.19.1, NumPy 1.24.4, open_clip_torch 2.32.0, OpenAI CLIP 1.0 (commit `dcba3cb`);
  - matplotlib 3.10.9 and imageio-ffmpeg 0.8.2.
- The code came from an archive of the payload, and `pip install .` installed it.
- Every command ran from an unrelated working directory: no `PYTHONPATH`, no development registry, and no module of the
  research repository importable or loaded.
- The checkpoints came from a separate folder of ordinary files. In this earlier test they were extracted from a local archive, before the
  download repositories were created.
- The text and joint-name encoders started from an empty `SAMOR_ENCODER_CACHE`.
- Not tested: other operating systems, Python or CUDA versions, GPUs, CPU-only machines, and real public downloads.

**Results.**

- **Install:** `pip install -r requirements.txt` and `pip install .` succeeded, and `pip check` reports no broken
  requirement.
- **Encoders on first use:** both downloaded into the empty cache, in 693 s on the test network (open_clip ViT-L-14
  1.71 GB, CLIP ViT-B/32 338 MB). Both SHA-256 hashes match the files listed in `THIRD_PARTY_NOTICES.md`.
  - The Hugging Face xet transfer stalled on this network, so the download used `HF_HUB_DISABLE_XET=1`.
  - **Copied cache:** a copy of the populated cache, used with the network blocked and `HF_HUB_OFFLINE=1`, gave
    bit-identical outputs.
  - **Files fetched separately:** the two encoder files, fetched with plain `curl` and placed in an empty cache, also
    gave bit-identical outputs with the network blocked.
- **Repeatability.** The same command and seed in a new process gave bit-identical arrays. Against the previously
  verified package outputs (same prompt, seed and toy rig), tokens are identical, and joints are identical apart from the
  float32 storage rounding of the rest `world` array (6e-8).
- **CPU.** The rest example also runs on CPU (15 s for 2 s of motion). It draws a different sample from the GPU, because
  the random streams differ.

### 6.2 Previous revision: only the two current generators (re-install and re-check)

That revision removed every generator config except `rest` and `firstframe`, removed the code
used only by the removed configs, and reduced the documentation to the two generators. Nothing changed in the model,
decoder, data or remaining sampler code. It was re-installed (`pip install --force-reinstall --no-deps .` from an archive
of the payload) into the same fresh environment as 6.1. The checkpoints came from a new folder that held only the 8
generator files, with no reference-only or older checkpoints. Results:

- **Configs:** `samor list` shows exactly `rest_new` (alias `rest`) and `firstframe_r33_expo` (alias `firstframe`), each
  with MaskT options `s42` and `s43`. Asking for a removed config name gives a one-line error that lists the two
  generators.
- **Weights:**
  - `samor verify-weights --config rest|firstframe` passes, with and without `--variant s43`.
  - Without `--config`, it passes and lists only the two reference-only S1 checkpoints as absent.
  - `--all` passes on the 8 files, and fails, naming the missing files, on a folder without the `s43` files.
- **Quickstarts:** both examples (also with `--toy quadruped`), the Python quickstart of `README.md` and both `s43` options run.
  - Every output reads back with `samor.results.load`, with finite arrays, the requested frames at 30 fps, and
    checkpoint SHA-256 values that match `WEIGHTS_MANIFEST.json`.
  - rest outputs satisfy `world = body + root_path`, with the root path starting at x = y = 0.
  - first-frame outputs carry no root fields.
  - `samor generate` and `samor preview` run, and each preview has the requested frames at 30 fps.
- **Unchanged results:** on the same prompts, seeds and toy rigs, tokens, joints and previews are identical to the outputs
  of the previous revision. The CLI route and the Python quickstart give the same arrays as the examples, and so does a
  repeat run in a new process.
- **Removed names:** none of the removed config names, aliases, weight ids or file names occurs in the installed package,
  its configs or these documents.
- **Refusals:** each of 39 cases raises its typed error, and the CLI prints a one-line message:
  - missing weights, listing the files the config needs;
  - no weights directory set;
  - a truncated file under a release name, and truncated or random files given by path;
  - a removed paper-era checkpoint given by path (unregistered);
  - a reference-only S1 given as a tokenizer;
  - cross-family combinations;
  - unknown configs and variants;
  - lengths outside 16–64 or non-integer, and `seconds` that are not a whole number of frames;
  - a rig of one generator given to the other.

### 6.3 Package checks against the research pipelines

These checks ran on the release payload itself, in an isolated process: an empty working directory, `PYTHONPATH` set to
the payload only, and checkpoints found only through `SAMOR_WEIGHTS_DIR`. The code they exercised is unchanged in this
revision.

- **Generation parity:** fixed inputs and seeds were compared with the previously verified outputs and with the research
  pipelines.
  - Rest (single window and continuation): tokens and joints are bit-identical to the previously verified package
    outputs. Those outputs had in turn matched the research pipelines token-for-token.
  - First-frame at 24, 32, 48 and 64 frames (3 rigs × 2 seeds): joints are identical to the research length interface
    (max difference 0.0). Requests of 16 and 37 frames give 16 and 37 frames, from 4 and 10 tokens.
- **Training and encoding:** 4-step training gave bit-identical weights, and the caches rebuilt identically. Since then,
  the training modules changed only in docstrings and comments, and by the removal of a cache builder that served only an
  unreleased experiment.
- **Payload scan:** finds none of the following:
  - machine paths, user names, e-mail addresses or credentials;
  - symlinks or bytecode;
  - imports outside `samor`, PyTorch, NumPy, einops, open_clip, CLIP, the preview libraries and the standard library.

  The caption file holds exactly the two allowed fields, and its checksum matches.

### 6.4 This revision: motion transfer and documentation

This revision adds `samor.transfer` (with `samor transfer`, `samor verify-weights --transfer`, the three-panel transfer preview
and `examples/transfer_toy.py`) and rewrites the README. The generator code paths are unchanged. It was installed the same way
as 6.2 into the environment of 6.1, with a weights folder holding the 8 generator files and the transfer S1, and run from an
unrelated directory. Results:

- **Generators unchanged.** On the toy rigs, both examples and the README quickstart give arrays identical to the previous
  revision's, and the preview MP4 files are byte-identical. `samor list` still shows only the two generators.
- **Weights.** `verify-weights --config rest|firstframe`, `--transfer`, `--all` and the no-argument form pass. `--transfer`
  fails, naming the file, on a folder without the transfer S1.
- **Transfer example.** `examples/transfer_toy.py` and `samor transfer` on the JSON files it writes give identical arrays;
  `--prepare` on already prepared input changes nothing; the README snippet runs. The GIFs in `docs/media/` are reproduced
  byte for byte by `samor preview`.
- **Port vs the research route.** Six clips (Mixamo human to human with different joint counts; Truebones animals to an AMASS
  human and back) were transferred both by the original evaluation code and by `samor.transfer` with the same inputs:
  - with the same joint-name embeddings, the tokens are identical on 6 of 6 clips and positions differ by at most 1.5e-4;
  - with the names embedded by the package (the normal route), the embeddings differ by at most 6.8e-4 and positions by at
    most 0.026 (mean at most 0.0013) on the same clips.
- **Paper numbers.** The Mixamo paired-transfer evaluation (first 64 frames of 107 clips on 8 characters, every ordered pair,
  the stored velocity, joints beyond 72 dropped as in the original code) recomputed through `samor.transfer` with
  package-embedded names (×10⁻², normalised units):

  | | recomputed | paper evaluation file |
  |---|---|---|
  | all pairs (5,992) | 6.74 | 6.71 |
  | within the standard topology (1,284) | 6.65 | 6.52 |
  | standard → different joint counts (1,712) | 6.89 | 6.93 |
  | same-character reconstruction | 3.69 | 3.74 |

  The original evaluation code itself, re-run on one pair (Goblin → Mousey), gives 6.646 against the stored 6.646.
- **Refusals.** A missing transfer file, a generator or rest tokenizer given as the transfer S1, the transfer S1 given as a
  generator tokenizer, 15 or 65 frames, a moving root, 73 joints, a target pose of the wrong shape and non-finite input each
  raise a typed error.
- **Isolation.** No module of the research repository is importable or loaded.

## 7. Code provenance

The model, data and sampler modules under `samor/` were copied from the project's research repository, with package imports and concise documentation. The research inference and training scripts are re-implemented without changing the
arithmetic. The long-sequence module `samor/longseq_v1.py` preserves the rest tokenizer’s computation
(strategy hash `271adfb2…`). `RELEASE_MANIFEST.json` lists the SHA-256 of every file in this release.
