# Data

Everything is on Hugging Face: <https://huggingface.co/datasets/QCRI/MMCQA-SemEval27>.
Nothing is duplicated in this repository.

The default region is `mena`. For a country track, use the region and language from
the [dataset config](https://huggingface.co/datasets/QCRI/MMCQA-SemEval27).
For example, `qa_china_zh` uses `--region china --tracks zh --task qa`.

## download_data.py

One command gets the rows, the media archives, and unpacks them into the paths the rows use:

```bash
pip install huggingface_hub pyarrow

python download_data.py --tracks en --splits dev --root ~/mmcqa              # one track
python download_data.py --tracks en msa arz --splits dev devtest --root ~/mmcqa
python download_data.py --task qa --tracks ajp --splits train --root ~/mmcqa  # no audio
python download_data.py --tracks en --splits train --root ~/mmcqa --no-media  # rows only
python download_data.py --region china --tracks zh --splits dev --root ~/mmcqa
python download_data.py --region india --tracks hi te --splits dev --root ~/mmcqa
```

It ends by checking that every image and clip a row points at is on disk.
The China command writes `rows/qa_china_dev_zh.parquet` and `rows/sqa_china_dev_zh.parquet`.
Use `--region china --track zh` with the baseline for the same data.

## Rows

Rows are small and load in one line. Media is referenced by relative path.

```python
from datasets import load_dataset

qa  = load_dataset("QCRI/MMCQA-SemEval27", "qa_mena_en",  split="dev")      # Task 2
sqa = load_dataset("QCRI/MMCQA-SemEval27", "sqa_mena_arz", split="devtest") # Task 1
```

| field | Task 1 (`sqa_*`) | Task 2 (`qa_*`) | meaning |
|---|---|---|---|
| `id` | ✓ | ✓ | the same item carries the same id in the spoken and written tasks |
| `image` | ✓ | ✓ | relative path, `images/<id>.jpg` |
| `audio` | ✓ | — | relative path, `audio/<lang>/<id>.wav`, 24 kHz mono |
| `question` | — | ✓ | the question as text |
| `answer` | train, dev | train, dev | the reference answer |

| split | items per MENA track | has `answer` |
|---|---|---|
| train | 10,000 | yes |
| dev | 1,000 | yes |
| devtest | 1,000 | no — the development phase is scored on it |
| test | — | released for the evaluation period |

## Media

Images and audio ship as zip archives that unpack into exactly the paths the rows use, so
download only the tracks you work on.

```python
import zipfile
from huggingface_hub import hf_hub_download

REPO, ROOT = "QCRI/MMCQA-SemEval27", "mmcqa"     # ROOT: where you keep the media

for name in ["images_mena_devtest.zip", "audio_mena_arz_devtest.zip"]:
    path = hf_hub_download(REPO, f"archives/{name}", repo_type="dataset")
    with zipfile.ZipFile(path) as zf:
        zf.extractall(ROOT)                      # -> mmcqa/images/, mmcqa/audio/arz/
```

```text
archives/images_mena_{train,dev,devtest}.zip           -> images/<id>.jpg
archives/images_<country>_<lang>_<split>.zip           -> images/<id>.jpg
archives/audio_<region>_<lang>_<split>.zip             -> audio/<lang>/<id>.wav
```

The four MENA tracks share one image archive per split. Country tracks use a separate
image archive per language. An audio archive is about 2–4 GB for train and a tenth of
that for dev or devtest.

Joining the rows to the files is then a path join:

```python
import os
from datasets import Audio, Image

sqa = (sqa.map(lambda r: {"image": os.path.join(ROOT, r["image"]),
                          "audio": os.path.join(ROOT, r["audio"])})
          .cast_column("image", Image()).cast_column("audio", Audio(sampling_rate=24000)))
```

## Audio

The spoken questions in train, dev and devtest are synthetic, each clip voice-cloned from a
real speaker of that variety, single channel at 24 kHz. Speakers do not cross splits. The
test set will use human recordings.
