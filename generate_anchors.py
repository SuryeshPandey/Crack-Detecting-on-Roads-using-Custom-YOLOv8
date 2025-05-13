import os
import numpy as np
from sklearn.cluster import KMeans
from glob import glob

# Change this path to where your label .txt files are stored
label_dir = "F:/crack_detection_yolopv2/data/raw/rdd2022/datasets/train/labels"
label_files = glob(os.path.join(label_dir, "*.txt"))

# Collect all normalized width-height pairs
wh_list = []
for file in label_files:
    with open(file, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 5:
                _, _, _, w, h = map(float, parts)
                wh_list.append([w, h])

wh_array = np.array(wh_list)

# Run KMeans clustering to find 5 anchors
kmeans = KMeans(n_clusters=5, random_state=0, n_init=10)
kmeans.fit(wh_array)
anchors_normalized = kmeans.cluster_centers_

# Scale to image size
anchors_scaled = anchors_normalized * 640
anchors_scaled = np.round(anchors_scaled).astype(int)

print("📐 Suggested anchors (width, height):")
print(anchors_scaled.tolist())
