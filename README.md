
# 🚧 Crack Detection Using Custom YOLOv8 Architecture

An advanced object detection system built on top of **YOLOv8**, tailored for detecting road surface cracks. This project integrates multiple attention mechanisms and custom enhancements for precise and reliable crack localization, trained on a subset of the **RDD2022** dataset.

---

## 📌 Overview

This project uses a custom YOLOv8 backbone enhanced with:

- ✅ **CoordAttention** (Coordinate Attention)
- ✅ **SGAM** (Selective Global Attention Module)
- ✅ **GCC3** (Global Context Convolution)
- ✅ **Decoupled Detection Head**
- ✅ **MPCIoU Loss** for accurate bounding box regression

It is fully configurable using YAML files and supports training, evaluation, and visualization workflows.

---

## 🗂️ Project Structure

```
.
├── box_utils.py                     # Bounding box utilities
├── coord_attn.py                   # Coordinate attention module
├── dataset_utils.py               # Dataset loading and augmentation
├── debug_dataset.py               # Visualization and debugging tool
├── evaluate_model.py              # Evaluation metrics and predictions
├── gcc3.py                         # Global context convolution module
├── generate_anchors.py            # Anchor generation logic
├── generate_split_paths.py        # Train/val split generation
├── model_with_yolov8_backbone.py  # Custom YOLOv8 model definition
├── remove_duplicates.py           # Removes duplicate samples
├── sgam.py                         # Selective global attention module
├── train_yolov8_crack_final.py    # Training entry point
├── visualize_both.py              # Visualizes predicted vs true bounding boxes
├── model_config.yaml              # Model architecture config
├── training_config.yaml           # Training hyperparameters
├── yolov8_crack.yaml              # YOLOv8 data config
├── rdd2022_train_small.txt        # Training image paths
├── rdd2022_val_small.txt          # Validation image paths
└── requirements.txt               # Python dependencies
```

---

## 🧠 Model Details

**Backbone:** YOLOv8 (custom modified)  
**Attention Modules:**  
- `CoordAttention` (for spatial-channel dependency)
- `SGAM` (global spatial focus)

**Neck & Head:**  
- Custom decoupled head for objectness/classification separation  
- GCC3 blocks for context-aware representation  
- MPCIoU loss for improved localization accuracy

Configuration enabled via `model_config.yaml`:
```yaml
modules:
  use_gcc3: true
  use_sgam: true
  use_coord_attn: true
  use_decoupled_head: true
loss:
  type: mpciou
```

---

## 🧪 Dataset

**RDD2022 Subset**  
- `rdd2022_train_small.txt` and `rdd2022_val_small.txt` list the image paths  
- All paths are mapped in YOLOv8 format (`yolov8_crack.yaml`)

```yaml
names:
  0: crack
path: F:/crack_detection_yolov8/data/raw/rdd2022/datasets
```

---

## ⚙️ Training Configuration

Defined in `training_config.yaml`:

```yaml
training:
  epochs: 150
  batch_size: 16
  image_size: 640
  optimizer: adam
  scheduler: cosine
  lr: 0.001
```

Logging and checkpointing every epoch at `checkpoints/`.

---

## 💻 Setup Instructions

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Start Training

```bash
python train_yolov8_crack_final.py --config training_config.yaml
```

---

## 📈 Evaluation & Visualization

- **Run Evaluation:**  
  ```bash
  python evaluate_model.py
  ```

- **Visualize Results (GT vs Prediction):**  
  ```bash
  python visualize_both.py
  ```

- **Debug Dataloader:**  
  ```bash
  python debug_dataset.py
  ```

---

## 🛠️ Custom Components

- **`coord_attn.py`** – Coordinate Attention implementation  
- **`sgam.py`** – Selective Global Attention Module  
- **`gcc3.py`** – Convolution with global context awareness  
- **`remove_duplicates.py`** – Ensures no redundant samples in data

---

## 📋 Results

> To be updated after full training with metrics like:
- mAP@0.5
- IoU score
- Precision / Recall

---

## 👨‍💻 Author

**Suryesh Pandey**  
B.Sc. (Computing) | Bennett University   
Linkedin: [SuryeshPandey](https://www.linkedin.com/in/suryesh-pandey-61b7a2291)

---

