# SAMoR Objaverse-XL captions (`dataset/samor_oxl_captions_v1.jsonl`)

**What it is.** The released dataset metadata is limited to two things: **Objaverse-XL object ids and caption text**.
There are no motions, poses, meshes, skins, rigs, embeddings, token caches, file paths, splits, timings or other
identifiers in it.

| | |
|---|---|
| file | `dataset/samor_oxl_captions_v1.jsonl` (UTF-8, one JSON object per line, sorted by id) |
| rows | 61,386 Objaverse-XL objects |
| captions | 119,777 |
| checksum | `dataset/CHECKSUMS.json` (SHA-256 of the file, row and caption counts) |

## Schema

```json
{"oxl_sha256": "<64 lower-case hex>", "captions": ["<caption>", "..."]}
```

- `oxl_sha256` is the Objaverse-XL identifier of the source file: the SHA-256 of the file contents, which Objaverse-XL
  uses as each object's `sha256`. Every id is unique.
- `captions` is a non-empty list of distinct, non-empty strings.

**How the caption list is built.** The captions were written per 64-frame window of the object's animation. For each
object they are ordered by window start, and exact duplicates are then dropped (the first occurrence is kept). The text is
otherwise verbatim. Window timing is not released, so a caption cannot be mapped to a time range.

## Which objects are included

**Coverage.** The rows are the Objaverse-XL characters of the SAMoR paper's dataset (its training and validation lists)
that meet both conditions:

- they have generated captions;
- they are identified by an Objaverse-XL SHA-256.

**How the ids were checked.**

- Every id matches the file name of a source file in the Objaverse-XL download used to build the dataset.
- For 604 source files available locally, the SHA-256 of the file contents equals the file name.
- The ids were not cross-checked against the official Objaverse-XL annotation table, because no copy was available
  offline.

**Not included:**

- 5,814 SHA-identified objects of the paper's lists, because they have no caption;
- 3,974 objects that the paper's data identify only by an Objaverse 1.0 uid, because no verified mapping to an
  Objaverse-XL SHA-256 was available;
- captioned objects outside the paper's training and validation lists;
- captions of other sources (AMASS/HumanML3D, Truebones Zoo, Mixamo, UniML3D).

## How the captions were made

The SAMoR authors generated the captions with Gemini Flash from rendered keyframe strips of the animated mesh and
skeleton, as described in the paper's appendix.

- **What is stored.** The stored text is one caption per 64-frame window of the animation: the first caption variant of
  each window.
- **Quality.** The captions describe motion and were not hand-checked.

## Relation to the released models

**Paper data.** These captions are the Objaverse-XL text of the paper's dataset. The paper-era first-frame generators,
which are not part of this release, were trained with them.

**Released generators.** The two generators in this release (`rest`, `firstframe`) were trained on other data: UniML3D
captions, Mixamo, Truebones and MANN.

**Reproducibility.** This file is therefore not a complete or reproducible copy of any model's training data.

## Licence and attribution

**The released captions and metadata are licensed under CC BY 4.0, to the extent of the authors’ rights.**

- **Objects.** Every Objaverse-XL object keeps its own licence. Obtain the objects from Objaverse-XL under those terms.
- **Captions.** The authors generated these annotations with Gemini Flash. The license does not cover the referenced source assets; see `THIRD_PARTY_NOTICES.md`.

## Preparing motion inputs

For generation and transfer with your own assets, use the [data preparation scripts](docs/DATA_PREPARATION.md).
They accept GLB / GLTF / FBX / BVH or joint arrays; caption metadata is not required for inference.

## Loading

```python
import json
rows = {}
with open('dataset/samor_oxl_captions_v1.jsonl', encoding='utf-8') as f:
    for line in f:
        r = json.loads(line)
        rows[r['oxl_sha256']] = r['captions']
```

`python examples/load_captions.py dataset/samor_oxl_captions_v1.jsonl --check dataset/CHECKSUMS.json` validates the
schema and the checksum.
