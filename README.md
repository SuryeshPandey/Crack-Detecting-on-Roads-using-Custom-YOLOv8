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
![mAP](https://img.shields.io/badge/mAP@0.5-0.92-success?style=for-the-badge)

<br>

<table>
<tr>
<td align="center"><img src="roadcrack_samples/0ea1181e-dfc3-425d-95fd-3c4581510575.JPG" width="250"/><br><sub><b>Tight longitudinal crack · P:0.75</b></sub></td>
<td align="center"><img src="roadcrack_samples/f2d4d658-9348-485d-8751-3e47929e8b1a.JPG" width="250"/><br><sub><b>Faint transverse crack · P:0.79</b></sub></td>
<td align="center"><img src="roadcrack_samples/9e980398-a1af-4186-b5a0-c7b312a7ffd4.JPG" width="250"/><br><sub><b>Complex multi-crack · P:0.77</b></sub></td>
</tr>
</table>

<sub>🟩 <b>Green</b> = model prediction (with confidence) &nbsp;•&nbsp; 🟥 <b>Red</b> = ground truth</sub>

</div>

---

## 📖 Overview

**RoadCrack-YOLOv8** takes the pretrained **YOLOv8s** detector and surgically rewires its backbone with three lightweight attention/context modules that are tailored to the geometry of pavement cracks — which are long, thin, low-contrast, and easily lost against noisy asphalt.

Instead of training a detector from scratch, the project **injects custom blocks directly into the live YOLOv8 computation graph**, keeps the pretrained features, freezes the early layers, and fine-tunes with a warmup → full-unfreeze schedule. The result is a detector that holds onto crack structure (direction, continuity, texture) better than the stock network.

> 🎯 **Single class:** `crack` &nbsp;|&nbsp; 🗂️ **Dataset:** RDD2022 (50k+ images) &nbsp;|&nbsp; 🖼️ **Input:** 640 × 640 &nbsp;|&nbsp; 🏆 **0.92 mAP@0.5**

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

### 🖼️ Full Prediction Gallery

<sub>🟩 <b>Green</b> = model prediction (with confidence) &nbsp;•&nbsp; 🟥 <b>Red</b> = ground truth &nbsp;•&nbsp; all 28 held-out RDD2022 validation samples</sub>

<table>
<tr>
<td><img src="roadcrack_samples/0ea1181e-dfc3-425d-95fd-3c4581510575.JPG" width="210"/></td>
<td><img src="roadcrack_samples/18e2d1dc-d5c5-41ae-ac62-5f916254c42a.JPG" width="210"/></td>
<td><img src="roadcrack_samples/1e619309-b466-4556-9998-0b773dde8f0b.JPG" width="210"/></td>
<td><img src="roadcrack_samples/231dfe22-16e0-4797-9825-ec130b01f213.JPG" width="210"/></td>
</tr>
<tr>
<td><img src="roadcrack_samples/23d27492-70c9-4e5d-b30d-08b8e14fdfb2.JPG" width="210"/></td>
<td><img src="roadcrack_samples/26f0f0c6-4106-44e8-a058-96bb8da4217e.JPG" width="210"/></td>
<td><img src="roadcrack_samples/2b6c9666-c1b1-4e3f-847f-423e559c7ce8.JPG" width="210"/></td>
<td><img src="roadcrack_samples/2d7e9108-44fc-4134-b195-7b659361b123.JPG" width="210"/></td>
</tr>
<tr>
<td><img src="roadcrack_samples/344d04ca-00e9-42ec-b2e2-fe73daf4aacd.JPG" width="210"/></td>
<td><img src="roadcrack_samples/40731866-dfcd-46d5-bd7e-903bd80e6244.JPG" width="210"/></td>
<td><img src="roadcrack_samples/54c5c36e-cef8-4985-9384-7d3bbe0f0d24.JPG" width="210"/></td>
<td><img src="roadcrack_samples/72f4dcb8-208e-4fd4-9495-761094778f4a.JPG" width="210"/></td>
</tr>
<tr>
<td><img src="roadcrack_samples/77d01b45-99a5-4095-9ec6-c2668561377b.JPG" width="210"/></td>
<td><img src="roadcrack_samples/8406ea08-540c-492c-9411-bcc9b838a90e.JPG" width="210"/></td>
<td><img src="roadcrack_samples/90af77c6-047d-42f3-9bf9-ad9b5f6e4558.JPG" width="210"/></td>
<td><img src="roadcrack_samples/9e980398-a1af-4186-b5a0-c7b312a7ffd4.JPG" width="210"/></td>
</tr>
<tr>
<td><img src="roadcrack_samples/9f197188-0f68-44c8-916a-5a8adcea730c.JPG" width="210"/></td>
<td><img src="roadcrack_samples/b4dbc1b7-a3e2-4c8c-bc3f-666a0fae8f41.JPG" width="210"/></td>
<td><img src="roadcrack_samples/bb6246dd-b6ef-4937-baec-a887797355a7.JPG" width="210"/></td>
<td><img src="roadcrack_samples/cd223428-b485-43a6-ac9d-a9dce00757a6.JPG" width="210"/></td>
</tr>
<tr>
<td><img src="roadcrack_samples/ceb23f5c-6eca-480b-9527-b65bbd84ac15.JPG" width="210"/></td>
<td><img src="roadcrack_samples/d107b805-a2e6-4774-82d7-b8f8e76581e6.JPG" width="210"/></td>
<td><img src="roadcrack_samples/d5f59f60-9b80-4820-ab92-f1597600f9a6.JPG" width="210"/></td>
<td><img src="roadcrack_samples/e00ea517-97f1-4ea4-9469-0fa43ea2e2d5.JPG" width="210"/></td>
</tr>
<tr>
<td><img src="roadcrack_samples/e1683b83-52dc-49fe-899a-63e909754108.JPG" width="210"/></td>
<td><img src="roadcrack_samples/f2d4d658-9348-485d-8751-3e47929e8b1a.JPG" width="210"/></td>
<td><img src="roadcrack_samples/f7784b63-2c18-42df-9bee-b67bd348508b.JPG" width="210"/></td>
<td><img src="roadcrack_samples/fd85cef1-589c-4efc-8e60-22a39892abff.JPG" width="210"/></td>
</tr>
</table>

### 📈 Quantitative Performance

Trained on the RDD2022 pipeline (**50k+ images**, cleaned labels & splits) from a COCO-pretrained backbone, with **CIoU loss**, the **Ranger21** optimizer and partial layer freezing. Validated on mAP, mAR and F1.

| Checkpoint | mAP@0.5 | Notes |
|:---:|:---:|---|
| Epoch 41 | **0.87** | Strong early convergence |
| Epoch 100 | **0.92** | 🏆 Best — surpasses typical YOLOv8-s baselines |

```
mAP@0.5 progression
0.87  ██████████████████████████████████████▏           epoch 41
0.92  ████████████████████████████████████████████▏     epoch 100
      0.0                                          1.0
```

> ✅ **Headline: 0.92 mAP@0.5** at epoch 100 — a **+0.05** gain over epoch 41 — outperforming standard YOLOv8-s baselines on the same split, with consistent mAR and F1.

---

## 🧪 Dataset

Built on the **[RDD2022](https://github.com/sekilab/RoadDamageDetector)** (Road Damage Dataset) pipeline — **50k+ images** with cleaned labels and train/val splits. All damage types are collapsed into a single `crack` class for focused detection. Images are letterboxed/resized to 640×640 and labels are consumed in normalized YOLO `xywh` format.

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
