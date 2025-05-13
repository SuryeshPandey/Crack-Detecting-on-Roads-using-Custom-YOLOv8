from utils.dataset_utils import CrackDataset

# ✅ Load dataset with debug=True
dataset = CrackDataset("data/rdd2022_train_small.txt", img_size=640, debug=True)

# Check first 5 samples
for i in range(5):
    img, boxes = dataset[i]
    print(f"🔍 Image {i+1}: shape={img.shape}, boxes={boxes.shape}")
