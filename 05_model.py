"""
Step 4: Model Definition
==========================
Builds a Faster R-CNN detector with a ResNet-50 FPN backbone.

Why ResNet-50 FPN (not ResNet-18)?
    torchvision ships fasterrcnn_resnet50_fpn as a first-class model with
    pretrained COCO weights and a battle-tested FPN implementation.
    A ResNet-18 FPN would require manually wiring the backbone + FPN,
    adding code complexity with little benefit at this scale.
    ResNet-50 is still a lightweight backbone for detection tasks.

CLASSES:
    0 = background  (Faster R-CNN always reserves 0 for background)
    1 = large aircraft
    2 = small aircraft

Usage:
    from 05_model import build_model
    model = build_model()
"""

import os
from pathlib import Path

import torch
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


NUM_CLASSES = 3  # background + large + small

# Cached COCO weights downloaded manually (torchvision's downloader fails on
# macOS due to SSL cert issues; we load the file directly instead)
COCO_WEIGHTS_PATH = Path.home() / ".cache/torch/hub/checkpoints" / \
                    "fasterrcnn_resnet50_fpn_coco-258fb6c6.pth"


def build_model(num_classes: int = NUM_CLASSES, pretrained: bool = True) -> torch.nn.Module:
    """
    Load fasterrcnn_resnet50_fpn pretrained on COCO, then replace the
    classification head to match our num_classes.

    Why replace the head and not train from scratch?
        The backbone + FPN + RPN weights from COCO give us strong low-level
        feature detection for free. Only the final box classifier needs
        to be re-learned for our 3-class problem.

    Why load weights manually?
        torchvision's downloader uses Python's urllib which fails on this
        machine due to an SSL certificate issue. We download via curl and
        load the state dict directly.
    """
    # Build model architecture without weights first
    model = fasterrcnn_resnet50_fpn(weights=None)

    if pretrained:
        if COCO_WEIGHTS_PATH.exists():
            state_dict = torch.load(COCO_WEIGHTS_PATH, map_location="cpu")
            model.load_state_dict(state_dict)
            print(f"Loaded COCO weights from {COCO_WEIGHTS_PATH}")
        else:
            print(f"WARNING: COCO weights not found at {COCO_WEIGHTS_PATH}")
            print("  Run: curl -L --insecure -o ~/.cache/torch/hub/checkpoints/"
                  "fasterrcnn_resnet50_fpn_coco-258fb6c6.pth "
                  "https://download.pytorch.org/models/fasterrcnn_resnet50_fpn_coco-258fb6c6.pth")
            print("  Continuing with random weights...")

    # Replace the box predictor head — in_features stays the same,
    # only the output dimension changes to match our num_classes
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    return model


def count_parameters(model: torch.nn.Module) -> dict[str, int]:
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


if __name__ == "__main__":
    model = build_model()
    params = count_parameters(model)

    print(f"Model  : Faster R-CNN — ResNet-50 FPN")
    print(f"Classes: {NUM_CLASSES}  (0=background, 1=large, 2=small)")
    print(f"Params : {params['total']:,} total  |  {params['trainable']:,} trainable")
    print()

    # Forward pass smoke test — Faster R-CNN expects list of [3,H,W] tensors
    # In train mode it returns a loss dict; in eval mode it returns predictions
    model.eval()
    dummy_imgs = [torch.rand(3, 512, 512), torch.rand(3, 512, 512)]
    with torch.no_grad():
        preds = model(dummy_imgs)

    print("Eval-mode output (2 dummy 512×512 images):")
    for i, pred in enumerate(preds):
        print(f"  Image {i}:")
        print(f"    boxes  : {pred['boxes'].shape}")
        print(f"    labels : {pred['labels'].shape}  values={pred['labels'][:5].tolist()}")
        print(f"    scores : {pred['scores'].shape}  values={pred['scores'][:5].tolist()}")
    print()
    print("Model OK.")
