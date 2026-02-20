---
title: Township-Aware Feature Enrichment for RF-DETR

---

# Township-Aware Feature Enrichment for RF-DETR

## Goal

Add a lightweight township feature enrichment module that injects fine-grained township knowledge back into the county prediction pipeline. Unlike the simple auxiliary head (Plan 1), here township features actively influence county predictions at both training AND inference time.

---

## Prerequisites

- RF-DETR fine-tuned on county detection (~50 mAP@50 checkpoint)
- Township-level annotations (bounding boxes + township class labels)
- Mapping file: township → county (so every township label implies a county)

---

## Data Notes: Sliding Window Tiling

Our data comes from maps of different districts (Taipei, New Taipei, Hualien, etc.) cut into tiles using a sliding window with **90% overlap**.

**What this means:**
- Each window shifts by 10% of its size per step
- Each township/county region appears in many overlapping tiles
- Border regions between counties get very dense coverage

**Why this is fine for the enrichment approach:**
- High overlap = each township seen from many crop positions → model learns content, not position
- County borders appear in many tiles → lots of training signal for the hardest cases
- The enrichment module doesn't care how tiles were generated, it just needs decoder output with enough visual info to distinguish townships

**Things to watch:**
- **Tiles cutting through townships:** some tiles will show partial township regions at the edges. This adds noise to the township signal but isn't fatal. DETR handles partial objects.
- **Single-township tiles:** some tiles land entirely inside one township. Easy township prediction, but still useful — the model learns "these features = this township."
- **Border tiles are the most valuable:** they show where counties meet. Township features encode this boundary info directly. Make sure these exist in the dataset (with 90% overlap, they will).
- **Dataset size is large:** 90% overlap generates many tiles. Training is slower but the model doesn't care. Consider subsampling if training time is an issue.
- **Evaluation:** must merge predictions from overlapping tiles using NMS or similar. Don't double-count detections. (Already handled if baseline gets 50 mAP.)
- **Tile resolution:** make sure individual tiles are large enough in pixels for the model to see township-level visual differences (road density, terrain, coastline, buildings). If you can't visually distinguish townships in a tile, the model can't either.

---

## Architecture Overview

```
                    RF-DETR Backbone + Encoder + Decoder
                                    |
                              decoder_output
                              (hidden_dim = D)
                                    |
                        +-----------+-----------+
                        |                       |
                  township MLP               (identity)
                   D → D/2 → D/4                |
                        |                       |
                  township_head                 |
                  (D/4 → num_townships)         |
                        |                       |
                  township_features (D/4)       |
                        |                       |
                        +--------> concat <-----+
                                    |
                              (D + D/4) dim
                                    |
                              fusion layer
                            (D + D/4) → D
                                    |
                        +-----------+-----------+
                        |                       |
                  county_head               bbox_head
                  (D → num_counties)        (D → 4)
```

Key idea: the township MLP produces an intermediate feature vector. That vector does double duty:
1. Gets classified into township (auxiliary loss)
2. Gets concatenated with the original decoder output to enrich county prediction

---

## Step 1: Prepare the Data

- Merge county + township annotations into a single dataset
- Each tile can have:
  - County-level boxes (full or partial)
  - One or more township boxes (full or partial)
- Label mappings:
  - `county_id`: 0–21 (22 classes)
  - `township_id`: 0–389 (or however many townships)
  - `township_to_county`: dict mapping each township_id → county_id
- For township GT boxes, derive the county label from the mapping

---

## Step 2: Define the Enrichment Module

```python
class TownshipEnrichment(nn.Module):
    def __init__(self, hidden_dim, township_feat_dim, num_townships):
        super().__init__()
        # Township feature extractor
        self.township_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, township_feat_dim),  # D/4
            nn.ReLU(),
        )
        # Township classifier (auxiliary)
        self.township_head = nn.Linear(township_feat_dim, num_townships)

        # Fusion: combine original decoder output + township features
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim + township_feat_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
        )

    def forward(self, decoder_output):
        # decoder_output: (batch, num_queries, D)

        # Extract township features
        town_feat = self.township_mlp(decoder_output)       # (batch, num_queries, D/4)
        town_logits = self.township_head(town_feat)         # (batch, num_queries, num_townships)

        # Fuse with original features
        enriched = torch.cat([decoder_output, town_feat], dim=-1)  # (batch, num_queries, D + D/4)
        enriched = self.fusion(enriched)                           # (batch, num_queries, D)

        return enriched, town_logits
```

Typical dimensions (assuming RF-DETR hidden_dim=256):
- hidden_dim (D) = 256
- township_feat_dim (D/4) = 64
- Total new parameters: ~50K (tiny compared to full model)

---

## Step 3: Integrate Into RF-DETR

Modify the forward pass:

```python
# Original RF-DETR forward (simplified)
def forward(self, x):
    features = self.backbone(x)
    encoded = self.encoder(features)
    decoder_output = self.decoder(encoded)     # (batch, num_queries, D)

    # === NEW: township enrichment ===
    enriched, town_logits = self.township_enrichment(decoder_output)

    # County and bbox heads now use enriched features
    county_logits = self.county_head(enriched)  # was: self.county_head(decoder_output)
    bbox_preds = self.bbox_head(enriched)       # was: self.bbox_head(decoder_output)

    return county_logits, town_logits, bbox_preds
```

---

## Step 4: Initialize for Pretrained Compatibility

**Critical trick:** Initialize the fusion layer so the model starts from pretrained behavior.

```python
# Initialize fusion layer weights
# First D columns = identity-like, last D/4 columns = zero
# This means: at init, enriched ≈ decoder_output (township features ignored)

with torch.no_grad():
    # Zero out the full weight matrix
    self.fusion[0].weight.zero_()
    self.fusion[0].bias.zero_()

    # Set the first D×D block to identity
    for i in range(hidden_dim):
        self.fusion[0].weight[i, i] = 1.0
```

Why this matters:
- At initialization, fusion output ≈ original decoder output
- County head and bbox head behave exactly like the pretrained model
- Township influence starts at zero and gradually increases as the township MLP learns
- **No mAP collapse.** Model starts at ~50 mAP, not 0.

---

## Step 5: Load Pretrained Weights

```python
checkpoint = torch.load("rfdetr_county_finetuned.pth")
model.load_state_dict(checkpoint, strict=False)

# Then apply identity initialization for the fusion layer
model.township_enrichment.init_fusion_as_identity()
```

Everything loads except TownshipEnrichment, which is new.

---

## Step 6: Loss Function

Three losses:

```
L_county = CrossEntropy(county_logits, gt_county_id)
L_town   = CrossEntropy(town_logits, gt_township_id)       # auxiliary
L_bbox   = L1 + GIoU
```

For GT boxes without township labels, set L_town = 0.

```
L_total = L_county + λ_town * L_town + L_bbox + L_giou
```

Start with λ_town = 1.0. Tune later.

---

## Step 7: Training Schedule

### Phase 1 — Warm up enrichment module (3–5 epochs)

- Freeze: backbone, encoder, decoder, county_head, bbox_head
- Train: TownshipEnrichment only (township_mlp, township_head, fusion)
- LR: 1e-4
- Purpose: let township MLP learn meaningful features before they influence county predictions

### Phase 2 — Joint training (remaining epochs)

- Unfreeze everything
- LR for pretrained params: 1e-5
- LR for TownshipEnrichment: 1e-4 (or 5e-5)
- Use AdamW with weight decay

### Phase 3 — Fine-tune (optional, 5–10 epochs)

- Lower all LRs by 10x
- Purpose: squeeze out final performance

---

## Step 8: Inference

The township module stays at inference:

```
decoder_output → TownshipEnrichment → enriched features
                                    → township logits (optional output)
enriched → county_head → county prediction
enriched → bbox_head   → bounding box
```

Outputs:
- County prediction (main task)
- Township prediction (bonus, for free)
- Bounding boxes
- (Optional) segmentation masks if mask head is added later

Overhead: minimal (~50K params, one extra MLP forward pass).

---

## Step 9: Evaluation & Ablation

| Experiment | Description |
|---|---|
| Baseline | RF-DETR fine-tuned county only |
| Plan 1 | + auxiliary township head (no enrichment) |
| **Plan 3** | **+ township feature enrichment** |
| Plan 3 (no identity init) | Skip identity init trick → show it matters |
| Plan 3 (λ=0.5) | Lower township loss weight |
| Plan 3 (λ=2.0) | Higher township loss weight |
| Plan 3 (D/2 feat dim) | Larger township feature dimension |
| Plan 3 (no warmup) | Skip phase 1 |

Key comparisons:
- Baseline vs Plan 1 → does township supervision help at all?
- Plan 1 vs Plan 3 → does explicit feature enrichment beat implicit backbone improvement?
- Plan 3 vs Plan 3 (no identity init) → does initialization trick prevent mAP collapse?

---

## Paper Story

### Title Direction
"Township-Aware Feature Enrichment for Hierarchical Region Detection in Cartographic Imagery"

### Contribution Framing
1. **Problem**: District-level detection in maps can benefit from finer-grained township labels
2. **Method**: A lightweight enrichment module that extracts township features and fuses them with decoder representations for county prediction
3. **Key insight**: Township features provide complementary fine-grained evidence that county-level features alone miss
4. **Practical**: Pluggable module, works with pretrained DETR weights, minimal overhead

### Figures to Include
- Architecture diagram
- t-SNE of decoder features vs enriched features (show enriched features cluster better by county)
- Attention or gradient visualization showing what township features the model uses
- Ablation table
- Per-county mAP breakdown (show which counties benefit most from township enrichment)

---

## Risks & Mitigations

| Risk | Mitigation |
|---|---|
| Fusion layer disrupts pretrained behavior | Identity initialization trick |
| Township features are noise early on | Phase 1 warmup; identity init means noise is ignored at start |
| Overfitting on township features | Dropout in MLP; weight decay; λ_town tuning |
| Marginal improvement over Plan 1 | Try larger township_feat_dim; attention-based fusion instead of concat |
| County head forgets pretrained knowledge | Low LR for pretrained params; monitor county mAP during training |
| Partial townships in tiles (from sliding window) | Not fatal; model learns from visible portions; high overlap ensures full views exist elsewhere |
| Too many tiles from 90% overlap | Subsample if training too slow; or use as advantage (more data = more robust) |

---

## Files to Modify

1. **New file**: `township_enrichment.py` — the TownshipEnrichment module
2. **Model definition** — insert enrichment module between decoder and heads
3. **Loss / criterion** — add township CE loss
4. **Training script** — three-phase schedule, dual LR groups
5. **Dataset / dataloader** — return county_id + township_id per box
6. **Config** — add township_feat_dim, λ_town, num_townships, phase schedule

---

## Expected Outcome

Township supervision forces the model to learn fine-grained features. The enrichment module feeds these features explicitly into county and bbox predictions. County detection improves because the model now leverages township-level visual evidence (road patterns, terrain, building density, coastline) when making county-level decisions. Bounding boxes improve because township boundary knowledge helps localize county edges. The approach is compatible with sliding-window tiled map data and pretrained RF-DETR weights.