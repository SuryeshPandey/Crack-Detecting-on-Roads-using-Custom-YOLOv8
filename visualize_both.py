import os
import cv2
import torch
from ultralytics import YOLO
from utils.dataset_utils import CrackDataset
from utils.visualize_utils import draw_box
from train_yolov8_crack_final import inject_custom_blocks

def load_model(weights_path, device='cuda'):
    model = YOLO("yolov8s.yaml")  # keep full YOLO object
    inject_custom_blocks(model.model)  # inject inside .model

    state_dict = torch.load(weights_path, map_location=device)
    model.model.load_state_dict(state_dict)

    model.model.to(device).eval()
    return model

def visualize_both(model, dataset_path, save_dir="visuals_both", conf_thresh=0.35):
    os.makedirs(save_dir, exist_ok=True)
    dataset = CrackDataset(dataset_path, img_size=640)

    for idx in range(len(dataset)):
        try:
            img_tensor, labels = dataset[idx]
        except FileNotFoundError as e:
            print(e)
            continue  # skip missing images

        img = img_tensor.unsqueeze(0).to(next(model.model.parameters()).device)
        img_np = (img_tensor.permute(1,2,0).cpu().numpy()*255).astype('uint8')
        h, w = img_np.shape[:2]

        with torch.no_grad():
            results = model.predict(img, conf=conf_thresh)[0]

        # Boxes and scores
        boxes = results.boxes.xyxy.cpu().numpy()
        scores = results.boxes.conf.cpu().numpy()

        # Draw predictions
        for box, score in zip(boxes, scores):
            if score > conf_thresh:
                x1, y1, x2, y2 = map(int, box)
                img_np = draw_box(img_np, [x1, y1, x2, y2], color=(0, 255, 0), label=f"P:{score:.2f}")

        # Draw ground truth
        for label in labels:
            box = label[:4]
            x_center, y_center, bw, bh = box
            x1 = (x_center - bw/2) * w
            y1 = (y_center - bh/2) * h
            x2 = (x_center + bw/2) * w
            y2 = (y_center + bh/2) * h
            img_np = draw_box(img_np, [x1, y1, x2, y2], color=(255, 0, 0), label="GT")  # Red box

        save_path = os.path.join(save_dir, f"both_{idx+1}.jpg")
        cv2.imwrite(save_path, cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR))
        print(f"✅ Saved {save_path}")

if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load_model("checkpoints/yolov8_crack_epoch_60.pt", device=device)
    visualize_both(model, "data/rdd2022_val_small.txt")
