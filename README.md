<h1 align="center">SAMoR</h1>

<p align="center"><b>Motion Modelling for Articulated Objects of Any Skeleton and Topology</b></p>
<p align="center"><b>NeurIPS 2026</b></p>

<p align="center">
  <a href="https://circle-group.github.io/research/SaMoR/"><img alt="Project Page" src="https://img.shields.io/badge/Project_Page-6D28D9?style=for-the-badge&logo=githubpages&logoColor=white"></a>
  <a href="https://arxiv.org/abs/2607.02148"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2607.02148-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white"></a>
  <a href="https://huggingface.co/yzhanglp/SAMoR"><img alt="Model weights" src="docs/media/weights-badge.svg"></a>
  <a href="https://huggingface.co/datasets/yzhanglp/SAMoR-Caption"><img alt="Dataset" src="docs/media/dataset-badge.svg"></a>
</p>

<p align="center">
  <a href="https://yzhanglp.com/">Yuhao Zhang</a> ·
  <a href="https://virtualhumans.mpi-inf.mpg.de/">Gerard Pons-Moll</a> ·
  <a href="https://tolgabirdal.github.io/">Tolga Birdal</a>
</p>
<p align="center">Imperial College London · University of Tübingen</p>

<div align="center">
  <a href="https://circle-group.github.io/research/SaMoR/">
    <img src="docs/media/teaser.gif" alt="SAMoR cross-topology motion transfer teaser" width="100%">
  </a>
</div>

---

SAMoR learns a shared part-token representation of motion across different skeletons. It supports cross-topology
motion transfer and text-conditioned motion generation for humans, animals and other articulated objects.

## 📰 News

- **2026-12-09:** Code, pretrained models and caption metadata are released.

<a id="quick-start"></a>

## 💡 Quick Start

**Install** — Python 3.10, PyTorch 2.4.1 / CUDA 12.1.

```bash
git clone https://github.com/yzhanglp/SAMoR.git
cd SAMoR
python3.10 -m venv samor-env
source samor-env/bin/activate
pip install -r requirements.txt
pip install .
```

**Download weights** (1.88 GB).

```bash
python tools/download_weights.py --out weights
export SAMOR_WEIGHTS_DIR="$PWD/weights"
```

**Run** — example skeletons are included; no dataset needed.

```bash
# Rest-pose generation
python examples/generate_rest.py --out results/rest.npz --preview results/rest.mp4
# First-frame generation
python examples/generate_firstframe.py --out results/firstframe.npz --preview results/firstframe.mp4
# Motion transfer
python examples/transfer_toy.py --out results/transfer.npz --preview results/transfer.mp4
```

Outputs: joint positions (`.npz`), metadata (`.json`) and video (`.mp4`). First use downloads ~2 GB of encoders.

[Prepare your own character](docs/DATA_PREPARATION.md) · [Python API](docs/USAGE.md) · [Troubleshooting](docs/USAGE.md#troubleshooting) · [Tested results](docs/INSTALL_VALIDATION.md)

## 📦 Models

| Model | Input | Output |
|---|---|---|
| **Rest** | Text + rest pose | Body + root motion |
| **First-frame** | Text + first frame | Body motion, fixed root |
| **Transfer** | Source motion + target pose | Motion on the target skeleton |

Both generators are updated versions: rest uses UniMate / UniML3D's aligned rest poses; first-frame keeps the paper's tokenizer.
Their training scopes differ. [Model details](https://huggingface.co/yzhanglp/SAMoR) · [Training](REFERENCE.md#2-training-scope)

## 🎬 Examples

| Rest generation | First-frame generation |
|---|---|
| ![Y-Bot walking](docs/gallery/media/rest_ybot_walk.gif) | ![Dog walking](docs/gallery/media/ff_dog2_walk_s0.gif) |

First 1.6 s shown. [Full videos](docs/gallery/README.md).

| Human run → chicken | Eagle wing flap → human |
|---|---|
| ![Run transfer](docs/gallery/media/qual_run_human_to_chicken.gif) | ![Wing-flap transfer](docs/gallery/media/qual_wingflap_eagle_to_human.gif) |

[Blender videos: skeletons + meshes](docs/gallery/README.md). Transfer uses the paper’s qualitative cases.

## 📚 Dataset

[**SAMoR-Caption**](https://huggingface.co/datasets/yzhanglp/SAMoR-Caption) contains **119,777 motion captions for 61,386 Objaverse-XL objects**
from the paper's dataset. Captions describe 64-frame animation windows and are grouped by object, with duplicate text removed.
We release captions and object IDs; raw assets and motions must be obtained from their original sources.

```bash
hf download yzhanglp/SAMoR-Caption samor_oxl_captions_v1.jsonl CHECKSUMS.json --repo-type dataset --local-dir dataset
```

Each line in the JSONL file contains:

| Field | Description |
|---|---|
| `oxl_sha256` | Objaverse-XL source asset's SHA-256 identifier |
| `captions` | List of motion descriptions for that object |

These annotations are not the updated generators' full training data. [Collection, loading and validation](DATASET.md).

## 🏋️ Training

The repository includes token-cache encoding and MaskT / ResT training for both generator versions.
Use the [training configs](samor/configs/train/) with your prepared motion data;
see the [training guide](docs/USAGE.md#re-encoding-and-s2-training) and [checkpoint training scope](REFERENCE.md#2-training-scope).

<a id="citation"></a>

## 📝 Citation

<details>
<summary>BibTeX</summary>

```bibtex
@article{zhang2026samor,
  title = {{SAM}o{R}: Motion Modelling for Articulated Objects of Any Skeleton and Topology},
  author = {Zhang, Yuhao and Pons-Moll, Gerard and Birdal, Tolga},
  journal = {arXiv preprint arXiv:2607.02148},
  year = {2026},
  url = {https://arxiv.org/abs/2607.02148}
}
```

</details>

## 🙏 Acknowledgements

We thank [UniMate](https://github.com/Friedrich-M/UniMate) for releasing UniML3D, used to train our rest-pose (T-pose)
generator. This generator is an additional release component and is not part of the paper's evaluated models.

## 📄 License

[Code: MIT](LICENSE) · [Weights: CC BY-NC 4.0](https://huggingface.co/yzhanglp/SAMoR/blob/main/LICENSE) ·
[Captions: CC BY 4.0](https://huggingface.co/datasets/yzhanglp/SAMoR-Caption/blob/main/LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md).

