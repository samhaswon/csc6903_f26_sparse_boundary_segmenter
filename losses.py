from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


def area_target(mask: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    return F.interpolate(mask, size=size, mode="area")


def make_route_target(mask: torch.Tensor, tile_size: int, dilation: int = 1) -> torch.Tensor:
    maximum = F.max_pool2d(mask, tile_size, tile_size)
    minimum = -F.max_pool2d(-mask, tile_size, tile_size)
    mixed = (maximum - minimum) > 0.01
    if dilation:
        kernel = dilation * 2 + 1
        mixed = F.max_pool2d(mixed.float(), kernel, stride=1, padding=dilation) > 0
    return mixed


def make_lost_detail_tile_target(
    mask: torch.Tensor,
    tile_size: int,
    dilation: int,
    min_pixels: int = 1,
    threshold: float = 0.25,
) -> torch.Tensor:
    """Build tile targets for detail lost at quarter resolution.

    :param mask: Full-resolution binary segmentation target.
    :param tile_size: Native-resolution refinement tile size.
    :param dilation: Native-resolution dilation radius.
    :param min_pixels: Minimum lost-detail pixels needed for a positive tile.
    :param threshold: Reconstruction-error threshold for lost detail.
    :return: Binary target on the refinement tile grid.
    """
    if mask.ndim != 4 or mask.shape[1] != 1:
        raise ValueError("detail targets require [batch, 1, height, width] masks")
    if dilation < 0:
        raise ValueError("detail target dilation must be non-negative")
    if tile_size <= 0:
        raise ValueError("detail target tile size must be positive")
    if min_pixels <= 0:
        raise ValueError("detail target minimum pixels must be positive")
    if mask.shape[-2] % tile_size or mask.shape[-1] % tile_size:
        raise ValueError("detail target dimensions must be divisible by tile size")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("detail target threshold must be between zero and one")

    native_target = (mask >= 0.5).float()
    semantic_size = (mask.shape[-2] // 4, mask.shape[-1] // 4)
    if min(semantic_size) < 1:
        raise ValueError("detail targets require spatial dimensions of at least four")
    semantic_target = F.interpolate(native_target, size=semantic_size, mode="area")
    reconstructed = F.interpolate(
        semantic_target,
        size=mask.shape[-2:],
        mode="bilinear",
        align_corners=False,
    )
    lost_detail = (native_target - reconstructed).abs() >= threshold
    lost_detail = _dilate_region(lost_detail, dilation).float()
    lost_pixels_per_tile = F.avg_pool2d(
        lost_detail,
        kernel_size=tile_size,
        stride=tile_size,
    ) * (tile_size * tile_size)
    return (lost_pixels_per_tile >= min_pixels).to(mask.dtype)


def pool_detail_logits_to_tiles(
    detail_logits: torch.Tensor,
    tile_grid_size: tuple[int, int],
) -> torch.Tensor:
    """Max-pool proposal logits into bins aligned with the refinement grid.

    :param detail_logits: Pixel-level proposal logits.
    :param tile_grid_size: Height and width of the refinement routing grid.
    :return: One raw logit per refinement tile.
    """
    if detail_logits.ndim != 4 or detail_logits.shape[1] != 1:
        raise ValueError("detail logits require [batch, 1, height, width]")
    grid_height, grid_width = tile_grid_size
    height, width = detail_logits.shape[-2:]
    if grid_height <= 0 or grid_width <= 0:
        raise ValueError("detail tile grid dimensions must be positive")
    if height % grid_height or width % grid_width:
        raise ValueError("detail proposal dimensions must be divisible by the tile grid")
    return F.max_pool2d(
        detail_logits,
        kernel_size=(height // grid_height, width // grid_width),
        stride=(height // grid_height, width // grid_width),
    )


def soft_iou_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    pixel_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    probability = logits.sigmoid()
    if pixel_weight is None:
        pixel_weight = torch.ones_like(target)
    intersection = (pixel_weight * probability * target).sum(dim=(1, 2, 3))
    union = (pixel_weight * (probability + target - probability * target)).sum(
        dim=(1, 2, 3)
    )
    return (1.0 - (intersection + 1.0) / (union + 1.0)).mean()


def segmentation_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    pixel_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """BCE + soft IoU, optionally emphasizing pixels missed by a prior stage."""
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    if pixel_weight is None:
        bce = bce.mean()
    else:
        # Normalize so enabling correction weighting does not silently change the
        # overall side-loss scale relative to the final and routing losses.
        bce = (bce * pixel_weight).sum() / pixel_weight.sum().clamp_min(1.0)
    return bce + soft_iou_loss(logits, target, pixel_weight)


class SSIMLoss(nn.Module):
    """Single-channel, local-window SSIM loss for binary segmentation."""

    def __init__(
        self,
        window_size: int = 11,
        sigma: float = 1.5,
        c1: float = 0.01 ** 2,
        c2: float = 0.03 ** 2,
    ) -> None:
        super().__init__()
        if window_size <= 0 or window_size % 2 == 0:
            raise ValueError("window_size must be a positive odd number")
        coordinates = torch.arange(window_size, dtype=torch.float32) - window_size // 2
        gaussian = torch.exp(-(coordinates.square()) / (2.0 * sigma ** 2))
        gaussian = gaussian / gaussian.sum()
        kernel = torch.outer(gaussian, gaussian).view(1, 1, window_size, window_size)
        self.register_buffer("kernel", kernel)
        self.padding = window_size // 2
        self.c1 = c1
        self.c2 = c2

    def ssim_map(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Return local SSIM values without reducing their spatial dimensions."""
        if prediction.ndim != 4 or prediction.shape[1] != 1:
            raise ValueError("SSIMLoss expects [batch, 1, height, width] predictions")
        if prediction.shape != target.shape:
            raise ValueError("prediction and target must have the same shape")

        # Keep local statistics and reductions in FP32 under BF16 autocast.
        prediction = prediction.float()
        target = target.float()
        with torch.autocast(device_type=prediction.device.type, enabled=False):
            mu_prediction = F.conv2d(prediction, self.kernel, padding=self.padding)
            mu_target = F.conv2d(target, self.kernel, padding=self.padding)
            sigma_prediction = F.conv2d(prediction.square(), self.kernel, padding=self.padding) - mu_prediction.square()
            sigma_target = F.conv2d(target.square(), self.kernel, padding=self.padding) - mu_target.square()
            sigma_cross = F.conv2d(prediction * target, self.kernel, padding=self.padding) - mu_prediction * mu_target
            numerator = (2.0 * mu_prediction * mu_target + self.c1) * (2.0 * sigma_cross + self.c2)
            denominator = (mu_prediction.square() + mu_target.square() + self.c1) * (
                sigma_prediction + sigma_target + self.c2
            )
            return numerator / denominator.clamp_min(torch.finfo(prediction.dtype).eps)

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Keep the established global reduction exactly as a full spatial mean.
        with torch.autocast(device_type=prediction.device.type, enabled=False):
            return 1.0 - self.ssim_map(prediction, target).mean()


class FinalPredictionLoss(nn.Module):
    """BCE, per-sample soft IoU, and SSIM supervision for native logits only."""

    def __init__(
        self,
        bce_weight: float,
        iou_weight: float,
        ssim_weight: float,
        iou_smooth: float = 1.0,
        ssim_window_size: int = 11,
        ssim_sigma: float = 1.5,
    ) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.iou_weight = iou_weight
        self.ssim_weight = ssim_weight
        self.iou_smooth = iou_smooth
        self.ssim = SSIMLoss(ssim_window_size, ssim_sigma)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        # Explicit FP32 computations avoid BF16 reduction instability without
        # disabling AMP for the rest of the model.
        logits = logits.float()
        target = target.float()
        with torch.autocast(device_type=logits.device.type, enabled=False):
            bce = F.binary_cross_entropy_with_logits(logits, target)
            probability = logits.sigmoid()
            intersection = (probability * target).sum(dim=(1, 2, 3))
            union = probability.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) - intersection
            iou = (intersection + self.iou_smooth) / (union + self.iou_smooth)
            iou_loss = (1.0 - iou).mean()
        ssim_loss = self.ssim(probability, target)
        loss = self.bce_weight * bce + self.iou_weight * iou_loss + self.ssim_weight * ssim_loss
        return loss, {"final_bce": bce, "final_iou": iou_loss, "final_ssim": ssim_loss, "final_loss": loss}


def _dilate_region(region: torch.Tensor, radius: int) -> torch.Tensor:
    """Dilate a native-resolution binary region using only PyTorch pooling."""
    if radius < 0:
        raise ValueError("dilation radius must be non-negative")
    if radius == 0:
        return region.bool()
    kernel_size = radius * 2 + 1
    return F.max_pool2d(region.float(), kernel_size, stride=1, padding=radius) > 0


def _masked_per_sample_mean(values: torch.Tensor, region: torch.Tensor) -> torch.Tensor:
    """Average each image over its selected pixels, then average the batch."""
    region_float = region.to(dtype=values.dtype)
    masked_sum = (values * region_float).sum(dim=(1, 2, 3))
    masked_count = region_float.sum(dim=(1, 2, 3)).clamp_min(1.0)
    return (masked_sum / masked_count).mean()


class RefinementFocusedLoss(nn.Module):
    """Native-output supervision around boundaries, coarse mistakes, and refined tiles.

    Region construction intentionally uses detached tensors: it chooses where to
    supervise, but it neither changes routing nor creates a gradient path to the
    coarse prediction.
    """

    def __init__(
        self,
        bce_weight: float,
        ssim_weight: float,
        boundary_radius: int,
        region_dilation: int,
        ssim_window_size: int = 11,
        ssim_sigma: float = 1.5,
    ) -> None:
        super().__init__()
        if boundary_radius < 0 or region_dilation < 0:
            raise ValueError("refinement region radii must be non-negative")
        self.bce_weight = bce_weight
        self.ssim_weight = ssim_weight
        self.boundary_radius = boundary_radius
        self.region_dilation = region_dilation
        self.ssim = SSIMLoss(ssim_window_size, ssim_sigma)

    def forward(
        self,
        final_logits: torch.Tensor,
        target: torch.Tensor,
        coarse_logits: torch.Tensor,
        refined_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if final_logits.shape != target.shape:
            raise ValueError("final logits and target must have the same shape")
        if refined_mask.shape != target.shape:
            raise ValueError("refined mask and target must have the same shape")

        # These regions are training/evaluation diagnostics only; keep their
        # construction completely outside the final-logit gradient path.
        with torch.no_grad():
            target_binary = target.detach() >= 0.5
            # dilation(target) - erosion(target), where erosion(target) is
            # 1 - dilation(1 - target).  The boolean form below is their
            # difference and remains empty for all-zero/all-one masks.
            boundary_region = _dilate_region(target_binary, self.boundary_radius) & _dilate_region(
                ~target_binary, self.boundary_radius
            )
            coarse_logits = F.interpolate(
                coarse_logits.detach(),
                size=target.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            coarse_error_region = (coarse_logits.sigmoid() >= 0.5) != target_binary
            refined_region = refined_mask.detach().bool()
            refinement_region = boundary_region | coarse_error_region | refined_region
            ssim_region = _dilate_region(refinement_region, self.region_dilation)

        # Explicit FP32 math keeps reductions stable under BF16 autocast while
        # preserving gradients to final_logits.
        final_logits = final_logits.float()
        target = target.float()
        with torch.autocast(device_type=final_logits.device.type, enabled=False):
            bce_map = F.binary_cross_entropy_with_logits(final_logits, target, reduction="none")
            localized_bce = _masked_per_sample_mean(bce_map, refinement_region)
            ssim_loss_map = 1.0 - self.ssim.ssim_map(final_logits.sigmoid(), target)
            localized_ssim = _masked_per_sample_mean(ssim_loss_map, ssim_region)

        loss = self.bce_weight * localized_bce + self.ssim_weight * localized_ssim
        return loss, {
            "localized_bce": localized_bce,
            "localized_ssim": localized_ssim,
            "refinement_loss": loss,
            "refinement_region_fraction": refinement_region.float().mean(),
            "ssim_region_fraction": ssim_region.float().mean(),
            "boundary_region_fraction": boundary_region.float().mean(),
            "coarse_error_region_fraction": coarse_error_region.float().mean(),
            "refined_mask_fraction": refined_region.float().mean(),
        }
