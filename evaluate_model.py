import os
import torch
from ultralytics import YOLO
from utils.dataset_utils import CrackDataset
from train_yolov8_crack_final import inject_custom_blocks
from torchmetrics.detection.mean_ap import MeanAveragePrecision
import warnings

warnings.filterwarnings("ignore")

def load_model(weights_path, device='cuda'):
    model = YOLO("yolov8s.yaml")
    inject_custom_blocks(model.model)

    state_dict = torch.load(weights_path, map_location=device)
    model.model.load_state_dict(state_dict)

    model.model.to(device).eval()
    return model

def evaluate_model(model, dataset_path, conf_thresh=0.3, iou_thresh=0.5):
    device = next(model.model.parameters()).device
    dataset = CrackDataset(dataset_path, img_size=640)

    metric_map = MeanAveragePrecision(iou_type='bbox', iou_thresholds=[iou_thresh]).to(device)

    for idx in range(len(dataset)):
        try:
            img_tensor, labels = dataset[idx]
        except FileNotFoundError as e:
            print(e)
            continue

        img = img_tensor.unsqueeze(0).to(device)

        with torch.no_grad():
            results = model.predict(img, conf=conf_thresh, verbose=False)[0]

        # Collect predictions
        pred_boxes = results.boxes.xyxy.cpu()
        pred_scores = results.boxes.conf.cpu()
        pred_labels = torch.zeros_like(pred_scores, dtype=torch.int64)  # class 0 everywhere (int64)

        # Collect ground truths
        true_boxes = []
        true_labels = []

        for label in labels:
            x_center, y_center, bw, bh, _ = label.tolist()
            x1 = x_center - bw / 2
            y1 = y_center - bh / 2
            x2 = x_center + bw / 2
            y2 = y_center + bh / 2
            true_boxes.append([x1 * 640, y1 * 640, x2 * 640, y2 * 640])
            true_labels.append(int(0))

        target = {
            "boxes": torch.tensor(true_boxes, dtype=torch.float32),
            "labels": torch.tensor(true_labels, dtype=torch.int64)
        }
        pred = {
            "boxes": pred_boxes,
            "scores": pred_scores,
            "labels": pred_labels
        }

        # Update mAP metric
        metric_map.update([pred], [target])

    # Compute Metrics
    metrics = metric_map.compute()

    return metrics['map_50'].item()

if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dataset_path = "data/rdd2022_val_small.txt"

    checkpoints_dir = "checkpoints"
    save_results = []

    for epoch in range(1, 131):  # From 1 to 130
        ckpt_path = os.path.join(checkpoints_dir, f"yolov8_crack_epoch_{epoch}.pt")
        
        if not os.path.exists(ckpt_path):
            print(f"❌ Checkpoint not found for epoch {epoch}, skipping.")
            continue

        print(f"\n🔍 Evaluating checkpoint: {ckpt_path}")
        model = load_model(ckpt_path, device=device)
        map50 = evaluate_model(model, dataset_path)
        save_results.append((epoch, map50))

        print(f"🏆 Epoch {epoch}: mAP@0.5 = {map50:.4f}")

    print("\n================== Overall Evaluation Summary ==================")
    for epoch, mAP in save_results:
        print(f"Epoch {epoch:03d} → 🏆 mAP@0.5: {mAP:.4f}")
    print("===============================================================\n")
