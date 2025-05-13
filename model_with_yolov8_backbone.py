import torch
import torch.nn as nn
from ultralytics.nn.tasks import DetectionModel  # Import YOLOv8 backbone
from models.coord_attn import CoordAttention
from models.gcc3 import GCC3
from models.sgam import SGAM
from models.deco_head import DecoupledHead

class YOLOPv8Custom(nn.Module):
    def __init__(self, num_classes, anchors):
        super(YOLOPv8Custom, self).__init__()
        self.num_classes = num_classes
        self.anchors = anchors

        # Load YOLOv8s backbone
        self.backbone = DetectionModel(cfg='yolov8s.yaml')
        checkpoint = torch.load('yolov8s.pt', map_location='cpu')
        self.backbone.load_state_dict(checkpoint['model'].float().state_dict(), strict=False)
        print("✅ Loaded YOLOv8s backbone pretrained weights.")

        # Freeze early backbone layers initially (will unfreeze later)
        for param in self.backbone.model[0:6].parameters():  # Freeze first few layers
            param.requires_grad = False

        self.neck = nn.Sequential(
            GCC3(512),
            CoordAttention(512, 512),
            SGAM(512)
        )

        self.head = DecoupledHead(
            in_channels=512,
            num_anchors=len(anchors),
            num_classes=num_classes
        )

    def forward(self, x):
        x = self.backbone.model[:10](x)  # Extract features from YOLOv8 backbone
        x = self.neck(x)
        x = self.head(x)
        return x