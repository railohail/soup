"""
Township-Aware Feature Enrichment Module for RF-DETR.

Injects fine-grained township features back into the county prediction pipeline.
Township features actively influence county predictions at both training AND inference time.
"""
import math

import torch
import torch.nn as nn


class TownshipEnrichment(nn.Module):
    """Township feature enrichment module.

    Extracts township features from decoder output, classifies them (auxiliary loss),
    and fuses them back into the main feature stream via a gated residual connection.

    Architecture:
        decoder_output (D) -> township_mlp (D -> D/2 -> township_feat_dim)
                           -> township_head (township_feat_dim -> num_townships)
        enriched = decoder_output + gate * projection(township_feat)

    The gate is initialized to 0, so at init enriched = decoder_output exactly.
    Township influence grows from zero as the gate and projection learn.
    """

    def __init__(self, hidden_dim: int, township_feat_dim: int, num_townships: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.township_feat_dim = township_feat_dim
        self.num_townships = num_townships

        # Township feature extractor
        self.township_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, township_feat_dim),
            nn.ReLU(),
        )

        # Township classifier (auxiliary)
        self.township_head = nn.Linear(township_feat_dim, num_townships)
        prior_prob = 0.01
        bias_value = -math.log((1 - prior_prob) / prior_prob)
        self.township_head.bias.data = torch.ones(num_townships) * bias_value

        # Residual gate: projects township features back to hidden_dim,
        # scaled by a learnable gate initialized to 0.
        self.projection = nn.Linear(township_feat_dim, hidden_dim)
        self.gate = nn.Parameter(torch.zeros(1))

        # Zero-initialize projection so even if gate drifts, contribution starts near 0
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def forward(self, decoder_output):
        """Forward pass.

        Args:
            decoder_output: (num_layers, batch, num_queries, D) or (batch, num_queries, D)

        Returns:
            enriched: same shape as decoder_output, with township features fused in
            town_logits: township classification logits
        """
        # Handle both multi-layer (num_layers, B, Q, D) and single-layer (B, Q, D)
        if decoder_output.dim() == 4:
            num_layers, batch, num_queries, d = decoder_output.shape
            flat = decoder_output.reshape(num_layers * batch, num_queries, d)
            town_feat = self.township_mlp(flat)
            town_logits = self.township_head(town_feat)
            enriched = flat + self.gate * self.projection(town_feat)
            enriched = enriched.reshape(num_layers, batch, num_queries, d)
            town_logits = town_logits.reshape(num_layers, batch, num_queries, self.num_townships)
        else:
            town_feat = self.township_mlp(decoder_output)
            town_logits = self.township_head(town_feat)
            enriched = decoder_output + self.gate * self.projection(town_feat)

        return enriched, town_logits
