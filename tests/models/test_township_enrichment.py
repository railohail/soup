"""Tests for Township-Aware Feature Enrichment module."""

import pytest
import torch
import torch.nn as nn

from rfdetr.models.township_enrichment import TownshipEnrichment


class TestTownshipEnrichment:
    """Tests for the TownshipEnrichment module."""

    @pytest.fixture
    def hidden_dim(self):
        return 256

    @pytest.fixture
    def township_feat_dim(self):
        return 64

    @pytest.fixture
    def num_townships(self):
        return 369

    @pytest.fixture
    def module(self, hidden_dim, township_feat_dim, num_townships):
        return TownshipEnrichment(hidden_dim, township_feat_dim, num_townships)

    def test_init(self, module, hidden_dim, township_feat_dim, num_townships):
        """Module initializes with correct dimensions."""
        assert module.hidden_dim == hidden_dim
        assert module.township_feat_dim == township_feat_dim
        assert module.num_townships == num_townships

    def test_zero_init(self, module, hidden_dim):
        """Gate and projection are initialized to zero."""
        assert module.gate.item() == 0.0
        assert torch.allclose(module.projection.weight.data, torch.zeros_like(module.projection.weight.data))
        assert torch.allclose(module.projection.bias.data, torch.zeros_like(module.projection.bias.data))

    def test_zero_init_preserves_input(self, module, hidden_dim):
        """At initialization, enriched output should exactly equal the input."""
        batch, num_queries = 2, 300
        decoder_output = torch.randn(batch, num_queries, hidden_dim)

        module.eval()
        with torch.no_grad():
            enriched, town_logits = module(decoder_output)

        # With gate=0 and zero projection, enriched = decoder_output exactly
        assert torch.allclose(enriched, decoder_output, atol=1e-6), \
            "Enriched output should exactly equal decoder_output at init"
        assert enriched.shape == decoder_output.shape
        assert town_logits.shape == (batch, num_queries, module.num_townships)

    def test_forward_3d(self, module, hidden_dim):
        """Forward pass with 3D input (batch, queries, dim)."""
        batch, num_queries = 2, 300
        x = torch.randn(batch, num_queries, hidden_dim)

        enriched, town_logits = module(x)

        assert enriched.shape == (batch, num_queries, hidden_dim)
        assert town_logits.shape == (batch, num_queries, module.num_townships)

    def test_forward_4d(self, module, hidden_dim):
        """Forward pass with 4D input (layers, batch, queries, dim)."""
        num_layers, batch, num_queries = 4, 2, 300
        x = torch.randn(num_layers, batch, num_queries, hidden_dim)

        enriched, town_logits = module(x)

        assert enriched.shape == (num_layers, batch, num_queries, hidden_dim)
        assert town_logits.shape == (num_layers, batch, num_queries, module.num_townships)

    def test_gradients_flow(self, module, hidden_dim):
        """Gradients flow through both enriched output and township logits."""
        batch, num_queries = 2, 100
        x = torch.randn(batch, num_queries, hidden_dim, requires_grad=True)

        enriched, town_logits = module(x)
        loss = enriched.sum() + town_logits.sum()
        loss.backward()

        assert x.grad is not None
        assert x.grad.abs().sum() > 0

    def test_parameter_count(self, hidden_dim, township_feat_dim, num_townships):
        """Enrichment module should be lightweight."""
        module = TownshipEnrichment(hidden_dim, township_feat_dim, num_townships)
        n_params = sum(p.numel() for p in module.parameters())
        # township_mlp: 256*128 + 128 + 128*64 + 64 = 41,152
        # township_head: 64*369 + 369 = 23,985
        # projection: 64*256 + 256 = 16,640
        # gate: 1
        # Total: ~81,778
        assert n_params < 150_000, f"Too many parameters: {n_params}"
        assert n_params > 10_000, f"Too few parameters: {n_params}"

    def test_custom_feat_dim(self, hidden_dim, num_townships):
        """Custom township_feat_dim works correctly."""
        feat_dim = 128  # D/2 instead of D/4
        module = TownshipEnrichment(hidden_dim, feat_dim, num_townships)

        batch, num_queries = 2, 100
        x = torch.randn(batch, num_queries, hidden_dim)
        enriched, town_logits = module(x)

        assert enriched.shape == (batch, num_queries, hidden_dim)
        assert town_logits.shape == (batch, num_queries, num_townships)


class TestLWDETRWithEnrichment:
    """Test LWDETR model integration with township enrichment."""

    def test_build_model_with_enrichment(self):
        """build_model creates model with enrichment when configured."""
        import argparse
        from rfdetr.main import populate_args
        from rfdetr.models.lwdetr import build_model

        args = populate_args(
            num_classes=22,
            hidden_dim=256,
            num_townships=369,
            use_township_enrichment=True,
            encoder="dinov2_windowed_small",
            dec_layers=4,
            sa_nheads=8,
            ca_nheads=16,
            dec_n_points=2,
            num_windows=2,
            patch_size=16,
            projector_scale=["P4"],
            out_feature_indexes=[3, 6, 9, 12],
            resolution=704,
            positional_encoding_size=44,
            two_stage=True,
            lite_refpoint_refine=True,
            bbox_reparam=True,
            layer_norm=True,
            pretrain_weights=None,
            force_no_pretrain=True,
            segmentation_head=False,
        )

        model = build_model(args)

        assert model.use_township_enrichment is True
        assert model.township_enrichment is not None
        assert model.township_head is None  # head is inside enrichment
        assert isinstance(model.township_enrichment, TownshipEnrichment)

    def test_build_model_without_enrichment(self):
        """build_model creates model with simple head when enrichment disabled."""
        from rfdetr.main import populate_args
        from rfdetr.models.lwdetr import build_model

        args = populate_args(
            num_classes=22,
            hidden_dim=256,
            num_townships=369,
            use_township_enrichment=False,
            encoder="dinov2_windowed_small",
            dec_layers=4,
            sa_nheads=8,
            ca_nheads=16,
            dec_n_points=2,
            num_windows=2,
            patch_size=16,
            projector_scale=["P4"],
            out_feature_indexes=[3, 6, 9, 12],
            resolution=704,
            positional_encoding_size=44,
            two_stage=True,
            lite_refpoint_refine=True,
            bbox_reparam=True,
            layer_norm=True,
            pretrain_weights=None,
            force_no_pretrain=True,
            segmentation_head=False,
        )

        model = build_model(args)

        assert model.use_township_enrichment is False
        assert model.township_enrichment is None
        assert model.township_head is not None
        assert isinstance(model.township_head, nn.Linear)

    def test_build_model_no_townships(self):
        """build_model with no townships has no enrichment or head."""
        from rfdetr.main import populate_args
        from rfdetr.models.lwdetr import build_model

        args = populate_args(
            num_classes=22,
            hidden_dim=256,
            num_townships=0,
            use_township_enrichment=False,
            encoder="dinov2_windowed_small",
            dec_layers=4,
            sa_nheads=8,
            ca_nheads=16,
            dec_n_points=2,
            num_windows=2,
            patch_size=16,
            projector_scale=["P4"],
            out_feature_indexes=[3, 6, 9, 12],
            resolution=704,
            positional_encoding_size=44,
            two_stage=True,
            lite_refpoint_refine=True,
            bbox_reparam=True,
            layer_norm=True,
            pretrain_weights=None,
            force_no_pretrain=True,
            segmentation_head=False,
        )

        model = build_model(args)

        assert model.use_township_enrichment is False
        assert model.township_enrichment is None
        assert model.township_head is None


class TestCriterionWithEnrichment:
    """Test that SetCriterion works with enrichment module outputs."""

    def test_criterion_accepts_enrichment_outputs(self):
        """SetCriterion computes losses from enrichment model outputs."""
        from rfdetr.main import populate_args
        from rfdetr.models.lwdetr import build_criterion_and_postprocessors

        args = populate_args(
            num_classes=22,
            hidden_dim=256,
            num_townships=369,
            use_township_enrichment=True,
            township_loss_coef=1.0,
            encoder="dinov2_windowed_small",
            dec_layers=4,
            sa_nheads=8,
            ca_nheads=16,
            dec_n_points=2,
            num_windows=2,
            patch_size=16,
            projector_scale=["P4"],
            out_feature_indexes=[3, 6, 9, 12],
            resolution=704,
            positional_encoding_size=44,
            two_stage=True,
            lite_refpoint_refine=True,
            bbox_reparam=True,
            layer_norm=True,
            pretrain_weights=None,
            force_no_pretrain=True,
            group_detr=1,
            aux_loss=False,
            set_cost_class=2,
            set_cost_bbox=5,
            set_cost_giou=2,
            cls_loss_coef=1.0,
            bbox_loss_coef=5.0,
            giou_loss_coef=2.0,
            focal_alpha=0.25,
            device="cpu",
            segmentation_head=False,
        )

        criterion, postprocess = build_criterion_and_postprocessors(args)

        # Check that township loss is in the weight dict
        assert 'loss_township_ce' in criterion.weight_dict
        assert criterion.weight_dict['loss_township_ce'] == 1.0

        # Create fake outputs matching enrichment module output format
        batch, num_queries, num_classes = 2, 300, 23  # num_classes + 1
        outputs = {
            'pred_logits': torch.randn(batch, num_queries, num_classes, requires_grad=True),
            'pred_boxes': torch.sigmoid(torch.randn(batch, num_queries, 4, requires_grad=True)),
            'pred_township_logits': torch.randn(batch, num_queries, 369, requires_grad=True),
        }

        # Create fake targets (county boxes for detection, township boxes for aux loss)
        targets = [
            {
                'labels': torch.tensor([0, 5]),
                'boxes': torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.3, 0.3, 0.1, 0.1]]),
                'township_boxes': torch.tensor([[0.5, 0.5, 0.05, 0.05]]),
                'township_ids': torch.tensor([10]),
            },
            {
                'labels': torch.tensor([3]),
                'boxes': torch.tensor([[0.7, 0.7, 0.3, 0.3]]),
                'township_boxes': torch.tensor([[0.7, 0.7, 0.1, 0.1]]),
                'township_ids': torch.tensor([50]),
            },
        ]

        losses = criterion(outputs, targets)

        # Should have township loss
        assert 'loss_township_ce' in losses
        assert losses['loss_township_ce'].requires_grad

        # Should have standard losses
        assert 'loss_ce' in losses
        assert 'loss_bbox' in losses
        assert 'loss_giou' in losses


class TestConfigClasses:
    """Test config classes for enrichment."""

    def test_enrichment_model_config(self):
        from rfdetr.config import RFDETRLargeTownshipEnrichmentConfig

        config = RFDETRLargeTownshipEnrichmentConfig()
        assert config.num_townships == 369
        assert config.use_township_enrichment is True
        assert config.township_feat_dim is None  # defaults to hidden_dim // 4

    def test_enrichment_train_config(self):
        from rfdetr.config import TownshipEnrichmentTrainConfig

        config = TownshipEnrichmentTrainConfig(dataset_dir="/tmp/test")
        assert config.num_townships == 369
        assert config.use_township_enrichment is True
        assert config.township_feat_dim is None
        assert config.dataset_file == "hierarchy"
        assert config.township_loss_coef == 1.0

    def test_enrichment_config_custom_feat_dim(self):
        from rfdetr.config import RFDETRLargeTownshipEnrichmentConfig

        config = RFDETRLargeTownshipEnrichmentConfig(township_feat_dim=128)
        assert config.township_feat_dim == 128
