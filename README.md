<div align="center">

# 🚧 RoadCrack-YOLOv8

### Attention-Augmented YOLOv8 for Road Surface Crack Detection

*A custom YOLOv8 pipeline that fuses Coordinate Attention, Global-Context Convolution and a Selective Global Attention Module to find thin, faint and large-scale pavement cracks in the wild.*

<br>

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-1.13+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLOv8-00FFFF?style=for-the-badge&logo=yolo&logoColor=black)
![OpenCV](https://img.shields.io/badge/OpenCV-vision-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![License](https://img.shields.io/badge/Dataset-RDD2022-brightgreen?style=for-the-badge)

<br>

<table>
<tr>
<td align="center"><img src="roadcrack_samples/0ea1181e-dfc3-425d-95fd-3c4581510575%202.JPG" width="250"/><br><sub><b>Tight longitudinal crack · P:0.75</b></sub></td>
<td align="center"><img src="roadcrack_samples/f2d4d658-9348-485d-8751-3e47929e8b1a%202.JPG" width="250"/><br><sub><b>Faint transverse crack · P:0.79</b></sub></td>
<td align="center"><img src="roadcrack_samples/9e980398-a1af-4186-b5a0-c7b312a7ffd4%202.JPG" width="250"/><br><sub><b>Complex multi-crack · P:0.77</b></sub></td>
</tr>
</table>

<sub>🟩 <b>Green</b> = model prediction (with confidence) &nbsp;•&nbsp; 🟥 <b>Red</b> = ground truth</sub>

</div>

---

## 📖 Overview

**RoadCrack-YOLOv8** takes the pretrained **YOLOv8s** detector and surgically rewires its backbone with three lightweight attention/context modules that are tailored to the geometry of pavement cracks — which are long, thin, low-contrast, and easily lost against noisy asphalt.

Instead of training a detector from scratch, the project **injects custom blocks directly into the live YOLOv8 computation graph**, keeps the pretrained features, freezes the early layers, and fine-tunes with a warmup → full-unfreeze schedule. The result is a detector that holds onto crack structure (direction, continuity, texture) better than the stock network.

> 🎯 **Single class:** `crack` &nbsp;|&nbsp; 🗂️ **Dataset:** RDD2022 subset &nbsp;|&nbsp; 🖼️ **Input:** 640 × 640

---

## ✨ Key Features

| Feature | What it does |
|---|---|
| 🧩 **Live block injection** | Replaces selected `C2f` blocks inside YOLOv8 at runtime — no `.yaml` surgery needed |
| 🧭 **Coordinate Attention** | Encodes long-range dependencies along height & width — ideal for *directional* cracks |
| 🌐 **GCC3 (Global Context Conv)** | Multi-kernel (3×3, 5×5, dilated-3×3) context fusion for multi-scale crack texture |
| 🎛️ **SGAM** | Grouped channel attention + spatial attention to suppress asphalt noise |
| 🧊 **Staged fine-tuning** | Early layers frozen during warmup, then full backbone unfrozen automatically |
| 🔄 **Auto-resume** | Detects the latest checkpoint in `checkpoints/` and continues training |
| 📊 **mAP evaluation** | Sweeps every epoch checkpoint and reports mAP@0.5 via `torchmetrics` |
| 🖼️ **GT-vs-Prediction viz** | Side-by-side overlays saved to disk for qualitative review |

---

## 🧠 Architecture

```
          ┌──────────────────────── YOLOv8s backbone (pretrained) ────────────────────────┐
  input → │  Conv → Conv → C2f → Conv → [C2f]₄ → Conv → [C2f]₆ → Conv → [C2f]₈ → SPPF ...  │ → Detect head
          └───────────────────────────────────┬──────────┬──────────┬────────────────────┘
                                               │          │          │
                                   idx 4 ◄─────┘   idx 6 ◄┘   idx 8 ◄─┘
                              CoordAttention   GCC3 + SGAM      GCC3
```

The injection map used in [`train_yolov8_crack_final.py`](train_yolov8_crack_final.py):

| Backbone index | Original | Replaced with |
|:---:|---|---|
| **4** | `C2f` | `CoordAttention` |
| **6** | `C2f` | `GCC3` → `SGAM` (spatial + context) |
| **8** | `C2f` | `GCC3` |

<details>
<summary><b>🔬 Module internals (click to expand)</b></summary>

- **`coord_attn.py` — CoordAttention:** Pools features separately along H and W, builds direction-aware attention maps, and re-weights the input. Captures *where* a crack runs.
- **`gcc3.py` — GCC3:** Parallel 3×3, 5×5 and dilated-3×3 convolutions concatenated and merged with a 1×1 — multi-receptive-field context for cracks of varying width.
- **`sgam.py` — SGAM:** Grouped channel attention (squeeze-excite style) followed by a 7×7 spatial-attention gate over mean/max maps, suppressing background asphalt.
- **`box_utils.py`:** `xywh ↔ xyxy` conversion, vectorized IoU, and a min-point-distance (MPD) corner regression loss.
- **`model_with_yolov8_backbone.py`:** A standalone alternative model (`YOLOPv8Custom`) that stacks the neck modules + a decoupled head on top of the YOLOv8 feature extractor.

</details>

---

## 📁 Project Structure

```
Crack-Detecting-on-Roads-using-Custom-YOLOv8/
│
├── 🏋️  train_yolov8_crack_final.py   # Training entry point + block injection
├── 📏  evaluate_model.py             # mAP@0.5 sweep across checkpoints
├── 🖼️  visualize_both.py             # Draws GT (red) vs prediction (green)
├── 🧱  model_with_yolov8_backbone.py # Standalone custom model variant
│
├── 🧩 Custom modules
│   ├── coord_attn.py                # Coordinate Attention
│   ├── gcc3.py                      # Global Context Convolution
│   ├── sgam.py                      # Selective Global Attention Module
│   └── box_utils.py                 # IoU + box conversion utilities
│
├── 🗃️ Data tooling
│   ├── dataset_utils.py             # CrackDataset (image + YOLO label loader)
│   ├── generate_anchors.py          # KMeans anchor generation
│   ├── generate_split_paths.py      # Train/val split path lists
│   ├── remove_duplicates.py         # De-duplicates samples
│   ├── debug_dataset.py             # Dataloader sanity checks
│   ├── rdd2022_train_small.txt      # Training image paths
│   └── rdd2022_val_small.txt        # Validation image paths
│
├── ⚙️ Configs
│   ├── model_config.yaml            # Backbone / modules / anchors
│   ├── training_config.yaml         # Epochs, LR, schedule, logging
│   └── yolov8_crack.yaml            # YOLO data config (1 class: crack)
│
├── 🖼️  roadcrack_samples/            # Qualitative GT-vs-prediction gallery  ← see its own README
├── 📦  yolov8s.pt                    # Pretrained YOLOv8s weights
└── 📄  requirements.txt
```

> **Note on imports:** the scripts reference a package layout (`utils/`, `models/`, `configs/`, `data/`). Place the modules and configs into those folders (or adjust the import paths) before running — the files in this repo are the flat source of truth.

---

## ⚙️ Configuration

**Model** — [`model_config.yaml`](model_config.yaml)
```yaml
model:
  input_size: 640
  num_classes: 1            # crack
  anchors: [[490,192],[64,50],[230,63],[151,196],[159,499]]
modules:
  use_gcc3: true
  use_sgam: true
  use_coord_attn: true
  use_decoupled_head: true
```

**Training** — [`training_config.yaml`](training_config.yaml)
```yaml
training:
  epochs: 150
  batch_size: 16
  image_size: 640
  lr: 0.001
  optimizer: adam
  scheduler: cosine
  warmup_epochs: 3          # early layers frozen until here
  weight_decay: 0.0005
  save_interval: 1          # checkpoint every epoch
```

---

## 🚀 Quickstart

### 1️⃣ Install

```bash
git clone <your-repo-url>
cd Crack-Detecting-on-Roads-using-Custom-YOLOv8
pip install -r requirements.txt
pip install ultralytics torchmetrics      # core detector + metrics
```

### 2️⃣ Prepare data

Point the path lists (`rdd2022_train_small.txt`, `rdd2022_val_small.txt`) at your local RDD2022 images. Labels are read automatically from the matching `labels/` folder in YOLO format.

```bash
python generate_anchors.py        # (optional) recompute anchors via KMeans
python remove_duplicates.py       # (optional) clean the split
```

### 3️⃣ Train

```bash
python train_yolov8_crack_final.py
```
🔧 Injects the custom blocks → 🧊 freezes early layers → 🔥 unfreezes after warmup → 💾 checkpoints every epoch into `checkpoints/`. Auto-resumes from the latest checkpoint if one exists.

### 4️⃣ Evaluate

```bash
python evaluate_model.py          # mAP@0.5 for every checkpoint epoch
```

### 5️⃣ Visualize

```bash
python visualize_both.py          # saves GT-vs-prediction overlays
```

---

## 📊 Results

Qualitative predictions on held-out RDD2022 validation images live in
👉 **[`roadcrack_samples/`](roadcrack_samples/)** — see that folder's README for the full annotated gallery and how to read it.

Highlights from the samples:

| Scenario | Confidence | Observation |
|---|:---:|---|
| Tight longitudinal crack | **0.75** | Prediction hugs the ground-truth box almost perfectly |
| Faint transverse hairline | **0.79** | Detects a crack barely visible against smooth pavement |
| Multiple intersecting cracks | **0.77** | Separates longitudinal + transverse damage |
| Crack beside heavy vegetation | **0.53** | Finds the pavement edge crack despite distracting foliage |

> 📈 **Quantitative metrics** (mAP@0.5 / Precision / Recall across epochs) are produced by `evaluate_model.py`. Drop your numbers here after a full training run.

---

## 🧪 Dataset

Built on a subset of **[RDD2022](https://github.com/sekilab/RoadDamageDetector)** (Road Damage Dataset). All damage types are collapsed into a single `crack` class for focused detection. Images are letterboxed/resized to 640×640 and labels are consumed in normalized YOLO `xywh` format.

---

## 🙏 Acknowledgements

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) — base detector
- [RDD2022](https://github.com/sekilab/RoadDamageDetector) — road damage dataset
- Coordinate Attention, Global Context, and spatial-attention literature that inspired the custom modules

---

## 👨‍💻 Author

**Suryesh Pandey**
B.Sc. (Computing) · Bennett University
🔗 [LinkedIn](https://www.linkedin.com/in/suryesh-pandey-61b7a2291)

<div align="center">
<sub>⭐ If this project helped you, consider starring the repo.</sub>
</div>
