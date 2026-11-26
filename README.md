# YOLO26 Target Detection

> **Full step-by-step guide**
>
> **[Read the complete Target Detection documentation →](https://mahivram.github.io/atlas/projects/target-detection/)**
>
> The guide covers the project concepts, setup, monitor scaling, data collection, Roboflow annotation, training, and testing the model.

A Windows computer-vision project that fine-tunes Ultralytics YOLO26 to detect red circular targets in the Dot Pop game.

## Project at a glance

- **Model:** YOLO26 fine-tuned from `yolo26s.pt`.
- **Class:** `Target-Detection` only; it is not a general detector for people, cars, or other objects.
- **Dataset:** 10 labeled images (6 train, 3 validation, 1 test), exported from Roboflow.
- **Main scripts:** `train.py` trains the model; `screen_detector.py` previews detections on a monitor.

## Quick start

Run these commands from the repository folder in Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install ultralytics opencv-python mss numpy
.\.venv\Scripts\python.exe train.py
```

Training uses the CPU by default and may take a while. Ultralytics prints the output directory; the checkpoint to use is its `weights\best.pt`. If the run creates a new directory, update `MODEL_PATH` in `screen_detector.py`.

To try inference, open the Target Detection game in a browser on the selected monitor and run:

```powershell
.\.venv\Scripts\python.exe screen_detector.py
```

Press **Q** in the preview window to stop. See the [full guide](https://mahivram.github.io/atlas/projects/target-detection/) for a saved-image test, data collection, annotation, and result-review steps.

## Project files

| Path | Purpose |
| --- | --- |
| `game/` | Local Dot Pop game for collecting examples. |
| `collection/` | Original screenshots. |
| `dataset/` | Images, labels, splits, and `data.yaml`. |
| `train.py` | Model training configuration. |
| `screen_detector.py` | Local screen inference and preview. |
| `target_clicker.py` | Optional Windows mouse automation. |

## Safety and limitations

The small dataset demonstrates the workflow but cannot establish reliable accuracy; the test split contains only one image. `target_clicker.py` can send real mouse clicks and currently has `DEBUG_MODE = False`. Do not run it as-is: set `DEBUG_MODE = True` first and only use automation where permitted.
