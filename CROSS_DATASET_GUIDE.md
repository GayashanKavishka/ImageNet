# Cross-dataset validation on Kaggle (DoTA ↔ DADA)

`train_cross_dataset.py` trains on all videos of one dataset and tests on all videos of the other.
These cells go in the Kaggle notebook. The existing training scripts are not affected.

## Before you start

1. **Push `train_cross_dataset.py` to GitHub**, to the `main` branch of the repo that the notebook pulls.
   The first notebook cell pulls `Vipooshan-1998/ImageNet`. If you push to the fork `GayashanKavishka/ImageNet`,
   change the URL in that cell to `https://github.com/GayashanKavishka/ImageNet`.
2. In Kaggle, turn on the **GPU** and **Internet**, and add both the DoTA and DADA feature datasets with **Add Input**.
3. Run the existing setup cells first: git clone, `pip install -r requirements.txt`, and the spaCy download.
   Keep the pinned torch 2.0.0. The model crashes on the latest torch.

Each dataset needs:

```
<root>/obj_feat/*.npz                       negative videos have "neg" in the file name
<root>/frames_stats/positive|negative/*.npy
<root>/obj_idx_to_labels.json
<root>/i3d_feat/positive|negative/*.npy     can be somewhere else, see Cell 2
<root>/toas/*.txt                           can be somewhere else, see Cell 2
<split folder>/split.txt                    lists all the videos, one .npz name per line
```

## Cell 1: find your paths

```python
import os

for root, dirs, files in os.walk("/kaggle/input"):
    if "obj_feat" in dirs:
        print("ROOT      ", root, "->", sorted(dirs))
    if "split.txt" in files:
        print("SPLIT     ", root)
    if "positive" in dirs and "negative" in dirs:
        print("FEATURES  ", root)
    dirs[:] = [d for d in dirs if d not in ("obj_feat", "positive", "negative", "toas")]

print("Script found:", os.path.exists("train_cross_dataset.py"))
```

## Cell 2: settings (edit the paths)

Use the paths printed by Cell 1. The ones below are only examples.

```python
import subprocess

PATHS = [
    # DoTA
    "--dota_root", "/kaggle/input/YOUR-DOTA-DATASET",
    "--dota_split_path", "/kaggle/input/YOUR-DOTA-DATASET/splits_dota",
    "--dota_img_dataset_path", "/kaggle/input/YOUR-DOTA-DATASET/i3d_feat",
    "--dota_toas_path", "/kaggle/input/YOUR-DOTA-DATASET/toas",
    "--dota_fps", "10",
    # DADA
    "--dada_root", "/kaggle/input/YOUR-DADA-DATASET",
    "--dada_split_path", "/kaggle/input/YOUR-DADA-DATASET/splits_dada",
    "--dada_img_dataset_path", "/kaggle/input/YOUR-DADA-DATASET/i3d_feat",
    "--dada_toas_path", "/kaggle/input/YOUR-DADA-DATASET/toas",
    "--dada_fps", "10",
]

SETTINGS = [
    "--img_feat_dim", "4096",   # must match the frame features, see Cell 3
    "--n_frames", "50",
    "--num_epochs", "20",
    "--num_workers", "4",
]


def run_cross(train_on, test_on, *extra):
    """ Run one direction, show the output and save it to a log file """
    kind = "test" if "--test_only" in extra else "train"
    cmd = ["python", "-u", "train_cross_dataset.py", "--train_on", train_on, "--test_on", test_on,
           *PATHS, *SETTINGS, *extra]
    with open(f"logs-{kind}-{train_on}-to-{test_on}.txt", "w") as log:
        process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            print(line, end="")
            log.write(line)
    if process.wait() != 0:
        raise RuntimeError("The run failed. Read the error above.")
```

## Cell 3: check the feature size

```python
import glob
import numpy as np

for name in ("dota", "dada"):
    folder = PATHS[PATHS.index(f"--{name}_img_dataset_path") + 1]
    files = glob.glob(f"{folder}/positive/*.npy")
    print(name, np.load(files[0]).shape if files else f"no files in {folder}/positive")
```

The output is `(frames, feature size)`. Both datasets must show the **same feature size, from the same feature
extractor**. Put these numbers in `--img_feat_dim` and `--n_frames` in Cell 2, and run Cell 2 again if you change it.

## Cell 4: train on DoTA, test on DADA

```python
run_cross("dota", "dada")
```

## Cell 5: train on DADA, test on DoTA

```python
run_cross("dada", "dota")
```

If both do not fit in one Kaggle session, run each one in its own session. Training cannot resume from the middle.

## Cell 6: results table

```python
import json
import os
import pandas as pd

rows = []
for a, b in [("dota", "dada"), ("dada", "dota")]:
    path = f"model_checkpoints/cross_{a}_to_{b}/summary.json"
    if os.path.exists(path):
        summary = json.load(open(path))
        for kind in ("best_epoch", "last_epoch"):
            rows.append({"train": a, "test": b, "result": kind, **summary[kind]})

pd.DataFrame(rows).round(3)
```

## Cell 7: zip the outputs to download

```python
!zip -r cross_results.zip model_checkpoints/cross_* logs-*-to-*.txt
```

## Optional: test a saved model without training

```python
run_cross("dota", "dada", "--test_only", "1",
          "--checkpoint_model", "model_checkpoints/cross_dota_to_dada/last.pth")
```

## Reading the results

| Column | Meaning |
|---|---|
| `AP` | Average precision on the test dataset (%) |
| `mTTA` | Mean time to accident (seconds) |
| `TTA_R80` | Time to accident at 80% recall (seconds) |
| `recall_negative`, `recall_positive` | Frame-level recall for each class (0 to 1) |
| `frame_accuracy` | Frame-level accuracy (%) |
| `TN`, `FP`, `FN`, `TP` | Frame-level confusion matrix |
| `train_*` | Loss, AP and mTTA on the training dataset |

- **`last_epoch`** is the fairer result to report.
- **`best_epoch`** is chosen using the test dataset, so it is optimistic. `train_dota.py` chooses its epoch the same way.

## Common errors

| Error | Fix |
|---|---|
| `can't open file 'train_cross_dataset.py'` | The script is not in the GitHub repo yet. Push it and pull again. |
| `FileNotFoundError: dada: missing [...]` | A path in Cell 2 is wrong. Compare it with the output of Cell 1. |
| `mat1 and mat2 shapes cannot be multiplied` | `--img_feat_dim` does not match the features. See Cell 3. |
| `Need attn_mask if specifying the is_causal hint` | Torch is too new. Run the `requirements.txt` cell and restart the kernel. |
| `positive videos have TOA < 1` | Fix or remove those videos: check their files in `toas/`. |
| `name 'subprocess' is not defined` or `'run_cross' is not defined` | Run Cell 2 first. |
