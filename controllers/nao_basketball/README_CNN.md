# Hoop-setup CNN: LOW / MEDIUM / HIGH → shot preset 1 / 2 / 3

At the shooting spot, the NAO takes one `CameraTop` image, a small CNN says which of the three
hoop setups it is facing, and the controller picks the matching shot preset.

## Files

```
cs580_humanoid_final_project/
├── controllers/nao_basketball/
│   ├── nao_basketball.py    updated: camera, C / P keys, "collect" and "auto" modes
│   ├── hoop_setup.py        updated: place_hoops() can show any setup, rim position
│   ├── hoop_cnn.py          new: the network + image preprocessing (used by both sides)
│   ├── train_hoop_cnn.py    new: training script (run outside Webots)
│   └── hoop_cnn.pt          created by training
├── dataset/                 created by C or collect mode (images + manifest.csv)
└── results/                 created by auto mode when AUTO_RUNS > 1
```

The world file doesn't change: the NAO already has `CameraTop` and `supervisor TRUE`.

## Setup

Install the packages into the Python that Webots runs. The Webots console shows which one
(`python.exe -u nao_basketball.py`); you can change it in Tools > Preferences > Python command.

```
python -m pip install torch numpy pillow matplotlib
```

Collecting images needs nothing extra. PyTorch is only needed for training and for P / auto mode.

## 1. Check what the camera sees (2 minutes)

1. Keep `MODE = "keyboard"` and do the usual sequence: W, W, K, L, ←, D.
2. Press **C**. The robot tilts its head up, the hoops swap places a few times, and 60 images
   are saved to `dataset/LOW`, `dataset/MEDIUM` and `dataset/HIGH`. The console prints where
   each rim lands in the image:
   ```
   LOW: rim center at pixel (95, 57) of 160x120
   ```
3. Open a few images. Each hoop (rim and backboard) should be fully inside the frame. If one
   is cut off, change `CAPTURE_HEAD_PITCH` (more negative = look higher), delete `dataset/`,
   and press C again.

The head has to look up because the rims are 0.3–0.5 m above the camera and less than 1 m away,
which is 20–30° up. `CameraTop` only sees about ±24° vertically, so with a level head it would
mostly see the pole.

## 2. Collect the dataset

**Automatic (recommended):** set `MODE = "collect"` and start the simulation. Each run replays
your key sequence (`AUTOPILOT_KEYS`), captures 60 images at the shooting spot, and reloads the
world. The simulation switches to fast mode and pauses itself after `COLLECT_RUNS` runs
(25 runs = 1,500 images). Set `MODE` back to `"keyboard"` afterwards.

**By hand:** press **C** at the shooting spot in normal runs. Each press adds 60 images.
Use at least 5 runs, so the test set has its own runs.

How a capture works: the Supervisor shows each of the three setups in turn, from the robot's
exact pose. All three classes come from the same pose, so the hoop is the only thing that
changes between them. Labels come from the Supervisor. Image 0 of each setup is the plain
view; the others add small random offsets that imitate the robot stopping slightly off the
spot: the hoop moved up to ±2.5 cm, the head turned up to ±0.08 rad and tilted up to ±0.04 rad.

## 3. Train

```
cd controllers/nao_basketball
python train_hoop_cnn.py
```

This takes a few minutes on a laptop CPU. It prints accuracy and a confusion matrix, and writes
`hoop_cnn.pt`, `training_report.txt`, `training_curves.png`, `confusion_matrix.png` and
`sample_images.png` (the PNGs are ready for slides). Options: `--epochs`, `--data`, `--out`,
`--no-augment`.

## 4. Use it

- **Keyboard:** at the shooting spot press **P**. The console shows the CNN's answer, the
  probabilities, the true setup, and the preset it selected. Then press **O**.
- **`MODE = "auto"`:** the full run with no keys: autopilot, CNN, preset, shot. The console
  says whether the ball went through the hoop.
- **Evaluation:** `MODE = "auto"` with `AUTO_RUNS = 20` runs 20 randomized trials back to back,
  logs each one to `results/auto_runs.csv`, and prints the recognition rate and how often
  the ball went through the hoop. Run it again with `PRESET_SOURCE = "truth"` (perfect
  perception) as a baseline to compare against. Move or delete the old CSV before a new batch.

## The model (for the report)

- **Input:** 160×120 RGB from `CameraTop`, head at `HeadPitch = CAPTURE_HEAD_PITCH`.
- **Network:** 4 blocks of 3×3 conv → batch norm → ReLU → 2×2 max pool (16, 32, 64, 64 channels),
  4×5 average pool, then fully connected 1280 → 64 → 3. About 143k parameters. The 4×5 pool
  keeps a coarse layout: where the hoop sits in the image matters here.
- **Training:** AdamW (lr 1e-3, cosine schedule), label smoothing 0.05, early stopping on
  validation accuracy. Augmentation: shifts up to about 3%, rotation up to 2°, zoom up to 3%,
  brightness and contrast ±15%.
- **Split by session** (≈70/15/15): images from one capture come from the same pose, so a random
  split would put near-copies of test images into training.
- **Why the zoom augmentation is small:** from the shooting spot, MEDIUM and HIGH sit on the
  same line of sight. The difference is mostly apparent size (HIGH looks about 20% smaller).

`dataset/manifest.csv` also stores, for every image, the rim's position relative to the camera
(`rim_cam_x/y/z`, in meters) and its pixel position (`rim_u`, `rim_v`). These would be free
labels for a second output head (hoop direction or distance), if the team keeps the
one-CNN-two-heads design.

## Settings (top of nao_basketball.py)

| Setting | Default | What it does |
|---|---|---|
| `MODE` | `"keyboard"` | `"collect"` = make the dataset, `"auto"` = full autonomous run |
| `AUTOPILOT_KEYS` | `W W K L LEFT D` | the manual sequence the autopilot replays |
| `CAPTURE_HEAD_PITCH` | `-0.35` | head tilt for every CNN image (training and prediction) |
| `CAPTURE_PER_CLASS` | `20` | images per setup per capture |
| `COLLECT_RUNS` | `25` | runs in collect mode |
| `AUTO_RUNS` | `1` | trials in auto mode (more than 1 = evaluation batch) |
| `PRESET_SOURCE` | `"cnn"` | `"truth"` = oracle baseline |
| `PRESET_FOR_CLASS` | LOW 1, MEDIUM 2, HIGH 3 | which preset each setup uses |

## Troubleshooting

- **`CNN unavailable (No module named 'torch')`:** PyTorch isn't installed in the Python that
  Webots runs (see Setup).
- **`No model at ...`:** train first (step 3).
- **Warning that the model was trained at a different head pitch:** retrain after changing
  `CAPTURE_HEAD_PITCH`, or change it back.
- **`RUN FAILED: the grasp didn't engage`:** the autopilot didn't reach the ball. Increase
  `AUTOPILOT_PAUSE` or set `START_JITTER_XY = START_JITTER_YAW = 0`. Collect mode stops after
  3 failed runs in a row.
- **`requested velocity ... exceeds 'maxVelocity'` when shooting preset 3:** `SHOT_PRESETS[3] = 1.55`
  asks for 155% of the shoulder's maximum speed. Webots caps it at 100%, so preset 3 already
  runs at 1.0.
- **Git:** `dataset/` is tens of MB, so consider adding it to `.gitignore`. `hoop_cnn.pt` is
  about 0.6 MB and can be committed.
