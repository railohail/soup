---
title: Auxiliary Township Head for RF-DETR

---

# Auxiliary Township Head for RF-DETR

## Goal

Add a township classification head as an auxiliary task to improve county-level detection using RF-DETR's pretrained weights.

---

## Prerequisites

- RF-DETR fine-tuned on county detection (~50 mAP@50 checkpoint)
- Township-level annotations (bounding boxes + township class labels)
- Mapping file: township → county (so every township label implies a county)

---

## Step 1: Prepare the Data

- Merge county and township annotations into a single dataset
- Each image can have:
  - County-level boxes (class = county name)
  - Township-level boxes (class = township name)
- Create a label mapping:
  - `county_id`: 0–21 (22 classes)
  - `township_id`: 0–389 (or however many townships you have)
  - `township_to_county`: dict mapping each township_id → county_id
- For township GT boxes, you know both the township label AND the county label (derived from the mapping)

---

## Step 2: Modify the Model

Locate RF-DETR's classification head (the `class_embed` or equivalent linear layer).

Add one new head:

```python
# Original (pretrained)
self.county_head = nn.Linear(hidden_dim, num_counties)  # 22 classes

# New (randomly initialized)
self.township_head = nn.Linear(hidden_dim, num_townships)  # ~390 classes
```

Both heads take the same decoder output as input. Nothing else in the model changes.

---

## Step 3: Load Pretrained Weights

```python
checkpoint = torch.load("rfdetr_county_finetuned.pth")
model.load_state_dict(checkpoint, strict=False)
```

`strict=False` lets the new `township_head` stay randomly initialized while everything else loads from the checkpoint.

---

## Step 4: Modify the Loss

Extend the existing DETR loss (SetCriterion or equivalent).

After Hungarian matching, for each matched prediction–GT pair:

```
L_county = CrossEntropy(county_head(decoder_out), gt_county_id)     # original
L_town   = CrossEntropy(township_head(decoder_out), gt_township_id) # new
L_bbox   = L1 + GIoU                                                # original
```

**Important:**
- If a GT box only has a county label (no township), set `L_town = 0` for that pair
- If a GT box has a township label, compute both `L_county` (using the derived county) and `L_town`

Total loss:

```
L_total = L_county + λ_town * L_town + L_bbox + L_giou
```

Start with `λ_town = 1.0`. Tune later.

---

## Step 5: Training Schedule

### Phase 1 — Warm up township head (3–5 epochs)

- Freeze: backbone, encoder, decoder, county_head, bbox_head
- Train: township_head only
- LR: 1e-4
- Purpose: get township head to a reasonable state before it influences shared features

### Phase 2 — Joint training (remaining epochs)

- Unfreeze everything
- LR for pretrained params: 1e-5
- LR for township_head: 1e-4
- Use AdamW with weight decay

Use a learning rate scheduler (cosine or step decay).

---

## Step 6: Inference

**Throw away the township head.** Use the model exactly as before:

```
decoder_output → county_head → county prediction
decoder_output → bbox_head   → bounding box
```

The model API and output format are identical to the original. The only difference is that the backbone/encoder learned better features during training.

(Optional) Keep the township head if you also want township predictions as a bonus output.

---

## Step 7: Evaluation & Ablation

Run these experiments and compare:

| Experiment | Description |
|---|---|
| Baseline | RF-DETR fine-tuned on county only |
| + Township aux | Same model + township head during training |
| + Township aux (λ=0.5) | Lower township loss weight |
| + Township aux (λ=2.0) | Higher township loss weight |
| + Township aux (no warmup) | Skip phase 1, train jointly from start |

Report mAP@50 and mAP@50:95 for county detection across all experiments.

If township predictions are also useful, report township mAP as a secondary metric.

---

## Risks & Mitigations

| Risk | Mitigation |
|---|---|
| Township head destabilizes training | Phase 1 warmup; low λ_town initially |
| Not enough township annotations | Even partial coverage helps; zero out loss for missing labels |
| Township task too hard, no gradient signal | Check township loss is decreasing; if flat, reduce num classes or group rare townships |
| No improvement | Try λ_town sweep; check data quality; verify township annotations are correct |

---

## Files to Modify

1. **Model definition** — add `self.township_head`
2. **Loss / criterion** — add township CE loss term
3. **Training script** — two-phase schedule, dual LR
4. **Dataset / dataloader** — return both county_id and township_id per box
5. **Config** — add `lambda_town`, `num_townships`, `township_to_county` mapping

---

## Expected Outcome

Township supervision forces the shared backbone to learn finer-grained features. County detection improves because it benefits from these richer representations. The township head can be discarded at deployment with zero overhead.