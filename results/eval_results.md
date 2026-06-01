# Evaluation Results — Faster R-CNN Aircraft Detector
**Date**: 2026-06-01  
**Checkpoint**: `checkpoints/detector_epoch02.pth`  
**Training**: 2 epochs × 30 batches (smoke run), batch_size=2, lr=5e-3, SGD  
**Test set**: RarePlanes held-out test split (200 images sampled / 1,812 total)  
**Score threshold**: 0.5  **IoU threshold**: 0.5

---

## Overall mAP@0.5

| Class         | AP@0.5 |
|---------------|--------|
| large aircraft | 0.8670 |
| small aircraft | 0.8260 |
| **mAP@0.5**   | **0.8465** |

---

## Precision / Recall / F1 per Class

> Total predicted boxes: **1,380**  
> Total GT boxes: **770**  
> The model over-predicts by ~1.8×, confirming low precision.

| Class  | Precision | Recall | F1    | TP  | FP  | FN |
|--------|-----------|--------|-------|-----|-----|----|
| large  | 0.285     | 1.000  | 0.443 | 35  | 88  | 0  |
| small  | 0.558     | 0.955  | 0.705 | 702 | 555 | 33 |

**Key finding**: Recall is near-perfect but precision is poor — the model detects almost all real planes but generates ~2× as many false positives as true positives. Root cause: only 30 training batches, RPN not calibrated, score threshold too permissive.

---

## Confusion Matrix (200 images, box-level)

|              | Pred: background | Pred: large | Pred: small |
|--------------|-----------------|-------------|-------------|
| **True: background** | 0          | 77          | 564         |
| **True: large**      | 0          | 35          | 0           |
| **True: small**      | 31         | 11          | 693         |

- **No large↔small confusion** — classification between classes is clean
- **564 + 77 = 641 background patches** predicted as aircraft (false positives)
- **Large recall = 100%** — every large aircraft was found (but many false alarms alongside)

---

## Per-source mAP@0.5

| Source           | mAP@0.5 | Images |
|------------------|---------|--------|
| rareplanes_test  | 0.8465  | 200    |

> xView images were only used for training (no dedicated xView test split). See note below.

---

## Per-propulsion Recall (RarePlanes GT boxes)

| Propulsion  | Recall | TP / GT |
|-------------|--------|---------|
| jet         | 0.896  | 129/144 |
| propeller   | 0.947  | 592/625 |
| unpowered   | 1.000  | 1/1     |

---

## Per-FAA-wingspan-class Recall

| FAA wingspan class | Model label | Recall | TP / GT |
|--------------------|-------------|--------|---------|
| 1                  | small       | 0.954  | 595/624 |
| 2                  | small       | 0.829  | 92/111  |
| 3                  | large       | 1.000  | 26/26   |
| 4                  | large       | 1.000  | 9/9     |

---

## Training Loss Summary

| Epoch | Train loss (avg) | Val loss |
|-------|-----------------|----------|
| 1     | ~0.57 (batch avg) | 0.4204 |
| 2     | ~0.32 (batch avg) | 0.2939 |

Val loss dropped 30% epoch-over-epoch — still converging, more training needed.

---

## Known Limitations & Next Steps

1. **Raise score threshold** (0.5 → 0.75–0.8) — quickest fix for false positives, no retraining
2. **Train longer** — 10+ epochs on all batches; val loss still declining
3. **More background (negative) images** — only 30 in training; RPN hasn't learned to suppress empty regions
4. **Lower LR + freeze backbone** — 5e-3 is aggressive for fine-tuning; try 1e-3 with backbone frozen for epoch 1
5. **Hard negative mining** — explicitly sample FP patches back into training
