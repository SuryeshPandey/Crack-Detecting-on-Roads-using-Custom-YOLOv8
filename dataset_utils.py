import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset

class CrackDataset(Dataset):
    def __init__(self, list_path, img_size=640, debug=False):
        self.img_size = img_size
        self.debug = debug
        with open(list_path, 'r') as f:
            self.img_paths = f.read().splitlines()

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, index):
        img_path = self.img_paths[index]
        label_path = img_path.replace("images", "labels").replace(".jpg", ".txt").replace(".JPG", ".txt")

        # ---- Load image ----
        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(f"❌ Image not loaded: {img_path}")

        img = cv2.resize(img, (self.img_size, self.img_size))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        img = torch.from_numpy(img).permute(2, 0, 1)  # [C, H, W]

        # ---- Load labels ----
        boxes = []
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f.readlines():
                    parts = line.strip().split()
                    if len(parts) == 5:
                        _, x, y, w, h = map(float, parts)
                        cls = 0  # force all to crack class
                        boxes.append([x, y, w, h, cls])

        boxes = torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 5), dtype=torch.float32)

        return img, boxes
