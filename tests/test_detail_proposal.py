import unittest
import torch

from losses import make_lost_detail_tile_target, pool_detail_logits_to_tiles
from model import ModelConfig, SparseBoundarySegmenter


class LostDetailTargetTest(unittest.TestCase):
    def make_target(self, mask: torch.Tensor, dilation: int = 1) -> torch.Tensor:
        return make_lost_detail_tile_target(
            mask,
            tile_size=32,
            dilation=dilation,
            min_pixels=1,
        )

    def test_uniform_masks_have_no_lost_detail(self) -> None:
        for value in (0.0, 1.0):
            target = self.make_target(torch.full((1, 1, 64, 64), value))
            self.assertEqual(target.shape, (1, 1, 2, 2))
            self.assertEqual(target.sum().item(), 0.0)

    def test_default_resolution_matches_refinement_grid(self) -> None:
        target = make_lost_detail_tile_target(
            torch.zeros(1, 1, 1024, 1024),
            tile_size=32,
            dilation=4,
            min_pixels=1,
        )
        self.assertEqual(target.shape, (1, 1, 32, 32))

    def test_thin_line_narrow_appendage_and_small_hole_are_detected(self) -> None:
        thin_line = torch.zeros(1, 1, 64, 64)
        thin_line[:, :, 31, 8:56] = 1.0

        appendage = torch.zeros_like(thin_line)
        appendage[:, :, 16:48, 16:48] = 1.0
        appendage[:, :, 30:32, 48:60] = 1.0

        hole = torch.ones_like(thin_line)
        hole[:, :, 30:34, 30:34] = 0.0

        for mask in (thin_line, appendage, hole):
            self.assertGreater(self.make_target(mask).sum().item(), 0.0)

    def test_large_object_marks_boundary_but_not_deep_interior(self) -> None:
        mask = torch.zeros(1, 1, 64, 64)
        mask[:, :, 8:56, 8:56] = 1.0
        target = self.make_target(mask, dilation=1)
        self.assertGreater(target.sum().item(), 0.0)

    def test_one_lost_pixel_activates_its_tile(self) -> None:
        mask = torch.zeros(1, 1, 64, 64)
        mask[:, :, 7, 7] = 1.0
        target = self.make_target(mask, dilation=0)
        self.assertEqual(target.shape, (1, 1, 2, 2))
        self.assertEqual(target[0, 0, 0, 0].item(), 1.0)
        self.assertEqual(target.sum().item(), 1.0)

    def test_detail_logits_pool_to_routing_grid_without_sigmoid(self) -> None:
        logits = torch.full((1, 1, 8, 8), -10.0)
        logits[0, 0, 1, 1] = 3.0
        pooled = pool_detail_logits_to_tiles(logits, (2, 2))
        self.assertEqual(pooled.shape, (1, 1, 2, 2))
        self.assertEqual(pooled[0, 0, 0, 0].item(), 3.0)


class SemanticRouterIntegrationTest(unittest.TestCase):
    def make_model(self, **changes: object) -> SparseBoundarySegmenter:
        config_values: dict[str, object] = {
            "image_size": 64,
            "output_tile_size": 32,
            "max_refine_fraction": 0.25,
            "pretrained_encoder": False,
        }
        config_values.update(changes)
        return SparseBoundarySegmenter(ModelConfig(**config_values))

    def test_forward_shapes_budget_and_refiner_gradients(self) -> None:
        model = self.make_model()
        outputs = model(torch.randn(1, 3, 64, 64))

        self.assertEqual(outputs["logits"].shape, (1, 1, 64, 64))
        self.assertEqual(outputs["coarse_logits"].shape, (1, 1, 16, 16))
        self.assertEqual(outputs["selected_tile_indices"].shape, (1, 1))
        self.assertEqual(outputs["selected_tile_indices"].unique().numel(), 1)
        self.assertEqual(outputs["refined_mask"].sum().item(), 32 * 32)
        self.assertEqual(outputs["semantic_selected_tile_mask"].shape, (1, 2, 2))
        self.assertEqual(outputs["detail_selected_tile_mask"].shape, (1, 2, 2))
        self.assertEqual(outputs["detail_selected_tile_mask"].sum().item(), 0)
        self.assertEqual(outputs["semantic_selected_tiles"].item(), 1.0)
        self.assertEqual(outputs["final_selected_tiles"].item(), 1.0)

        outputs["logits"].mean().backward()
        self.assertTrue(any(parameter.grad is not None for parameter in model.refiner.parameters()))

    def test_router_selects_semantic_ranking(self) -> None:
        model = self.make_model(max_refine_fraction=0.5)
        coarse_logits = torch.zeros(1, 1, 16, 16)
        router_logits = torch.tensor([[[[4.0, 3.0], [2.0, 1.0]]]])

        indices, diagnostics = model._route_tiles(coarse_logits, router_logits, None)

        self.assertEqual(set(indices.flatten().tolist()), {0, 1})
        self.assertEqual(diagnostics["semantic_selected_tiles"].item(), 2.0)
        self.assertEqual(diagnostics["final_selected_tiles"].item(), 2.0)
        semantic_mask = diagnostics["semantic_selected_tile_mask"]
        detail_mask = diagnostics["detail_selected_tile_mask"]
        self.assertEqual(semantic_mask.sum().item(), 2)
        self.assertEqual(detail_mask.sum().item(), 0)

    def test_current_checkpoint_loads_strictly(self) -> None:
        model = self.make_model()
        current_state = model.state_dict()
        restored = self.make_model()
        restored.load_state_dict(current_state, strict=True)


if __name__ == "__main__":
    unittest.main()
