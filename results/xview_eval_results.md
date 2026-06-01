# xView-specific Evaluation Results

## Baseline (no xView training)
**Checkpoint**: `checkpoints/detector_epoch02.pth`  
**Training exposure**: ~0–4 xView images seen (2.9% of pool × 60 batches = statistical near-zero)  
**Images evaluated**: 27 (xView val split — held out from training)  
**Score threshold**: 0.5  **IoU threshold**: 0.5

| Class  | AP@0.5 | Precision | Recall | F1    |
|--------|--------|-----------|--------|-------|
| large  | 0.000  | 0.000     | 0.000  | 0.000 |
| small  | 0.000  | 0.000     | 0.000  | 0.000 |
| **mAP** | **0.000** | — | — | — |

Result: complete failure — the model never meaningfully trained on xView images due to random
batch sampling in the 30-batch smoke run.

---

## After 1-epoch xView fine-tuning
**Checkpoint**: `checkpoints/detector_xview_finetuned.pth`  
**Fine-tuning**: 1 epoch × 55 batches on xView train split only, backbone frozen, LR=1e-3  
**Images evaluated**: 27 (same held-out xView val split)  
**Score threshold**: 0.5  **IoU threshold**: 0.5

### mAP@0.5
| Class  | AP@0.5 |
|--------|--------|
| large  | 0.4139 |
| small  | 0.0000 |
| **mAP** | **0.2069** |

### Precision / Recall / F1
Total predicted boxes: 150  |  Total GT boxes: 224

| Class  | Precision | Recall | F1    | TP | FP | FN |
|--------|-----------|--------|-------|----|----|----|
| large  | 0.420     | 0.496  | 0.455 | 63 | 87 | 64 |
| small  | 0.000     | 0.000  | 0.000 | 0  | 0  | 97 |

### Per-xView-class Recall
| xView class    | Recall | TP / GT |
|----------------|--------|---------|
| cargo_plane    | 0.496  | 63/127  |
| small_aircraft | 0.000  | 0/97    |

### Observations
- Large aircraft (cargo planes) went from 0 → 49.6% recall after a single fine-tuning epoch.
- Small aircraft recall remains 0 — xView small aircraft are lower contrast and smaller in
  pixel area than RarePlanes chips; more epochs or a lower score threshold needed.
- 87 false positive "large" detections persist — the over-detection problem (score threshold
  too permissive) carries over from the base model.

---

## What a real training run would do

In a full training run (all batches, 10+ epochs), xView images would be seen repeatedly but
would still be heavily underrepresented vs RarePlanes (136 vs 4,346 images — a 32:1 ratio).
I would upsample xview in this case (also dependent on if we care about a certain class more).
I thought maybe with enough training steps, model may be become good at xview as well, but since I just run a few training steps b/c of time constraints, the model saw very few, which is why I wanted to do an xview fine-tuning step. 


