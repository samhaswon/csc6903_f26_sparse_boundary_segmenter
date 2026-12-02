"""Detached correction-utility supervision for the existing learned tile router."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping

import torch
import torch.nn.functional as F

EXPLORATION_STRATA = 4


@dataclass(frozen=True)
class RoutingSupervisionConfig:
    """Absolute-epoch routing transition saved independently of model architecture."""

    start_epoch: int = 10
    full_epoch: int = 20
    exploration_tiles: int = 32
    final_weight: float = 0.80

    def __post_init__(self) -> None:
        if self.start_epoch < 0 or self.full_epoch <= self.start_epoch:
            raise ValueError("utility epochs require 0 <= start_epoch < full_epoch")
        if self.exploration_tiles < 0:
            raise ValueError("exploration_tiles must be non-negative")
        if not 0.0 <= self.final_weight <= 1.0:
            raise ValueError("final_weight must be finite and between zero and one")

    def alpha(self, epoch: int) -> float:
        """Return the ramped utility coefficient capped by the configured final weight.

        :param epoch: Epoch stored by the training/checkpoint loop.
        """
        progress = min(1.0, max(0.0, (epoch - self.start_epoch)
                               / (self.full_epoch - self.start_epoch)))
        return progress * self.final_weight

    def exploration_for_epoch(self, epoch: int) -> int:
        """Enable exploration only when utility supervision has positive weight.

        :param epoch: Absolute zero-based epoch.
        """
        return self.exploration_tiles if self.alpha(epoch) > 0 else 0


def restore_routing_config(
    checkpoint: Mapping[str, object] | None,
    default: RoutingSupervisionConfig,
) -> RoutingSupervisionConfig:
    """Restore saved settings, filling a missing final weight from current defaults.

    :param checkpoint: Optional full training checkpoint.
    :param default: Settings for fresh or legacy training.
    """
    settings = checkpoint.get("routing_supervision") if checkpoint is not None else None
    if settings is None:
        return default
    if not isinstance(settings, dict):
        raise ValueError("routing_supervision checkpoint settings must be a dictionary")
    return RoutingSupervisionConfig(**{"final_weight": default.final_weight, **settings})


@torch.no_grad()
def sample_exploration_tiles(
    scores: torch.Tensor,
    selected_indices: torch.Tensor,
    count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample unique unselected tiles uniformly within four equal rank strata.

    :param scores: Actual routing scores with batch as the first dimension.
    :param selected_indices: Normal top-K indices, excluded from exploration.
    :param count: Total exploratory tiles per image.
    :return: Exploratory tile indices and zero-based outside-rank stratum labels.
    """
    scores = scores.detach().flatten(1)
    batch, tiles = scores.shape
    available = tiles - selected_indices.shape[1]
    if not 0 <= count <= available:
        raise ValueError("exploration count exceeds the unselected tile population")
    if count == 0:
        empty = selected_indices.new_empty((batch, 0))
        return empty, empty
    outside = scores.scatter(1, selected_indices, -torch.inf).argsort(
        dim=1, descending=True)[:, :available]
    strata = min(EXPLORATION_STRATA, available)
    sampled: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    for index in range(strata):
        start = index * (available // strata) + min(index, available % strata)
        end = start + available // strata + int(index < available % strata)
        size = count // strata + int(index < count % strata)
        ranks = torch.rand(batch, end - start, device=scores.device).topk(size, dim=1).indices
        sampled.append(outside[:, start:end].gather(1, ranks))
        labels.append(torch.full_like(ranks, index))
    return torch.cat(sampled, dim=1), torch.cat(labels, dim=1)


def gather_tiles(tensor: torch.Tensor, indices: torch.Tensor, tile_size: int) -> torch.Tensor:
    """Gather nonoverlapping single-channel tiles as [batch, tiles, pixels].

    :param tensor: Native-grid logits or masks with one channel.
    :param indices: Row-major tile indices.
    :param tile_size: Native tile side length.
    """
    columns = F.unfold(tensor, kernel_size=tile_size, stride=tile_size).transpose(1, 2)
    return columns.gather(1, indices.unsqueeze(-1).expand(-1, -1, tile_size * tile_size))


@torch.no_grad()
def sample_auxiliary_tiles(
    scores: torch.Tensor, selected_indices: torch.Tensor, count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Balance unique auxiliary samples below and above global routing rank 384.

    :param scores: Combined routing scores, with batch as the first dimension.
    :param selected_indices: Primary top-K indices excluded from both strata.
    :param count: Additional tiles per image, split equally when both strata fit.
    :return: Sampled indices and near/far stratum labels (zero/one).
    """
    scores = scores.detach().flatten(1)
    _, total = scores.shape
    if not 0 <= count <= total - selected_indices.shape[1]:
        raise ValueError("auxiliary count exceeds the non-primary tile population")
    ranked = scores.argsort(dim=1, descending=True)
    excluded = torch.zeros_like(scores, dtype=torch.bool).scatter(1, selected_indices, True)
    split = min(384, total)
    near_size, far_size = (count + 1) // 2, count // 2
    primary_count = selected_indices.shape[1]
    if near_size <= max(0, split - primary_count) and far_size <= max(
            0, total - split - primary_count):
        random = torch.rand(scores.shape, device=scores.device)
        random = random.masked_fill(excluded, -torch.inf).gather(1, ranked)
        near = ranked[:, :split].gather(1, random[:, :split].topk(near_size, dim=1).indices)
        far = ranked[:, split:].gather(1, random[:, split:].topk(far_size, dim=1).indices)
        return torch.cat((near, far), dim=1), torch.cat(
            (torch.zeros_like(near), torch.ones_like(far)), dim=1)
    sampled_images: list[torch.Tensor] = []
    image_labels: list[torch.Tensor] = []
    for order, primary in zip(ranked, excluded):
        near = order[:split][~primary[order[:split]]]
        far = order[split:][~primary[order[split:]]]
        near_count = min((count + 1) // 2, near.numel())
        far_count = min(count - near_count, far.numel())
        near_count = count - far_count
        sampled: list[torch.Tensor] = []
        labels: list[torch.Tensor] = []
        for index, (population, size) in enumerate(zip((near, far), (near_count, far_count))):
            choices = torch.randperm(population.numel(), device=scores.device)[:size]
            sampled.append(population[choices])
            labels.append(torch.full_like(choices, index))
        sampled_images.append(torch.cat(sampled))
        image_labels.append(torch.cat(labels))
    return torch.stack(sampled_images), torch.stack(image_labels)


@torch.no_grad()
def correction_utility(
    base_tiles: torch.Tensor,
    corrected_tiles: torch.Tensor,
    target_tiles: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return detached area-normalized net utility and fixed/broken pixel counts.

    :param base_tiles: Bilinearly upsampled coarse logits, [batch, tiles, pixels].
    :param corrected_tiles: Existing corrected logits with the same shape.
    :param target_tiles: Ground truth with the same shape, thresholded at 0.5.
    """
    target = target_tiles.detach() >= 0.5
    before = (base_tiles.detach() >= 0) != target
    after = (corrected_tiles.detach() >= 0) != target
    fixed = (before & ~after).sum(dim=-1).float()
    broken = (~before & after).sum(dim=-1).float()
    return (fixed - broken) / base_tiles.shape[-1], fixed, broken


def utility_ranking_loss(scores: torch.Tensor, utility: torch.Tensor) -> torch.Tensor:
    """Rank unequal utilities with magnitude weights and balanced sign-pair groups.

    Neutral-neutral and equal-utility pairs are omitted. Five group means prevent
    abundant neutral comparisons from overwhelming positive/negative comparisons.

    :param scores: Actual combined routing scores for sampled candidates.
    :param utility: Detached, area-normalized correction utility for the candidates.
    """
    scores = scores.float()
    utility = utility.detach().float()
    difference = utility.unsqueeze(2) - utility.unsqueeze(1)
    magnitude = difference.clamp_min(0)
    penalty = F.softplus(-(scores.unsqueeze(2) - scores.unsqueeze(1)))
    higher, lower = utility.unsqueeze(2), utility.unsqueeze(1)
    groups = (
        (higher > 0) & (lower < 0),
        (higher > 0) & (lower == 0),
        (higher == 0) & (lower < 0),
        (higher > 0) & (lower > 0),
        (higher < 0) & (lower < 0),
    )
    terms: list[torch.Tensor] = []
    active: list[torch.Tensor] = []
    for group in groups:
        weight = magnitude * group
        mass = weight.sum(dim=(1, 2))
        terms.append((penalty * weight).sum(dim=(1, 2)) / mass.clamp_min(1e-12))
        active.append(mass > 0)
    return (torch.stack(terms).sum(dim=0)
            / torch.stack(active).sum(dim=0).clamp_min(1)).mean()


@torch.no_grad()
def within_image_spearman(scores: torch.Tensor, utility: torch.Tensor) -> tuple[float, int]:
    """Return the sum of valid within-image correlations and the valid image count.

    :param scores: Candidate scores, [batch, candidates].
    :param utility: Candidate utilities with ties retained.
    """
    def ranks(values: torch.Tensor) -> torch.Tensor:
        ordered, order = values.sort(dim=1)
        starts = torch.cat((torch.ones_like(ordered[:, :1], dtype=torch.bool),
                            ordered[:, 1:] != ordered[:, :-1]), dim=1)
        groups = starts.long().cumsum(dim=1) - 1
        positions = torch.arange(values.shape[1], device=values.device).float().expand_as(values)
        mass = torch.zeros_like(values).scatter_add(1, groups, torch.ones_like(values))
        total = torch.zeros_like(values).scatter_add(1, groups, positions)
        average = (total / mass.clamp_min(1)).gather(1, groups)
        return torch.zeros_like(values).scatter(1, order, average)

    score_rank, utility_rank = ranks(scores.float()), ranks(utility.float())
    score_rank -= score_rank.mean(dim=1, keepdim=True)
    utility_rank -= utility_rank.mean(dim=1, keepdim=True)
    denominator = (score_rank.square().sum(dim=1)
                   * utility_rank.square().sum(dim=1)).sqrt()
    valid = denominator > 0
    rho = (score_rank * utility_rank).sum(dim=1) / denominator.clamp_min(1e-12)
    return float(rho[valid].sum()), int(valid.sum())


def candidate_supervision(
    outputs: dict[str, torch.Tensor | list[torch.Tensor]],
    mask: torch.Tensor,
    tile_size: int,
    enabled: bool,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Build detached sampled utility labels and optionally optimize the router.

    :param outputs: Normal forward outputs and optional detached exploratory tiles.
    :param mask: Native-resolution ground truth.
    :param tile_size: Native tile side length.
    :param enabled: Whether utility supervision has positive mixture weight.
    """
    router = outputs.get("utility_router_logits", outputs["router_logits"])
    coarse = outputs["coarse_logits"]
    final = outputs["logits"]
    if not all(isinstance(value, torch.Tensor) for value in (router, coarse, final)):
        raise TypeError("routing supervision requires tensor predictions")
    coarse_tile = coarse.shape[-1] // router.shape[-1]
    score_logits = router if enabled else router.detach()
    scores = (score_logits - F.avg_pool2d(
        coarse.detach().abs(), coarse_tile, coarse_tile)).float()
    metrics = {name: 0.0 for name in (
        "routing_selected_score_mean", "routing_selected_utility_mean",
        "routing_selected_beneficial_fraction", "routing_selected_neutral_fraction",
        "routing_selected_harmful_fraction", "routing_selected_pixels_fixed",
        "routing_selected_pixels_broken", "routing_selected_net_pixels",
        "routing_exploration_score_mean", "routing_exploration_utility_mean",
        "routing_exploration_tiles", "routing_sampled_score_mean", "routing_sampled_utility_mean",
        "routing_sampled_spearman_sum", "routing_sampled_spearman_images",
        "routing_sampled_spearman", "routing_sampled_positive_utility_capture",
        "routing_sampled_positive_utility_capture_sum",
        "routing_sampled_positive_utility_images", "routing_utility_candidates")}
    metrics.update({f"routing_exploration_stratum_{index}_tiles": 0.0
                    for index in range(EXPLORATION_STRATA)})
    selected = outputs.get("selected_tile_indices")
    if not isinstance(selected, torch.Tensor):
        if enabled:
            raise ValueError("utility supervision requires selected_tile_indices")
        return scores.sum() * 0, metrics
    explored = outputs.get("exploration_tile_indices", selected[:, :0])
    indices = torch.cat((selected, explored), dim=1)
    with torch.no_grad():
        base = F.interpolate(coarse.detach(), size=mask.shape[-2:], mode="bilinear",
                             align_corners=False)
        base_tiles = gather_tiles(base.float(), indices, tile_size)
        target_tiles = gather_tiles(mask.detach().float(), indices, tile_size)
        corrected = gather_tiles(final.detach().float(), selected, tile_size)
        if explored.shape[1]:
            corrected = torch.cat((corrected, outputs["exploration_logits"].flatten(2).float()),
                                  dim=1)
        utility, fixed, broken = correction_utility(base_tiles, corrected, target_tiles)
    candidate_scores = scores.flatten(1).gather(1, indices)
    loss = utility_ranking_loss(candidate_scores, utility)
    selected_count = selected.shape[1]
    selected_utility = utility[:, :selected_count]
    selected_scores = candidate_scores[:, :selected_count].detach()
    metrics.update({
        "routing_selected_score_mean": float(selected_scores.mean()),
        "routing_selected_utility_mean": float(selected_utility.mean()),
        "routing_selected_beneficial_fraction": float((selected_utility > 0).float().mean()),
        "routing_selected_neutral_fraction": float((selected_utility == 0).float().mean()),
        "routing_selected_harmful_fraction": float((selected_utility < 0).float().mean()),
        "routing_selected_pixels_fixed": float(fixed[:, :selected_count].sum(dim=1).mean()),
        "routing_selected_pixels_broken": float(broken[:, :selected_count].sum(dim=1).mean()),
        "routing_selected_net_pixels": float(
            (fixed[:, :selected_count] - broken[:, :selected_count]).sum(dim=1).mean()),
        "routing_exploration_tiles": float(explored.shape[1]),
        "routing_sampled_score_mean": float(candidate_scores.detach().mean()),
        "routing_sampled_utility_mean": float(utility.mean()),
        "routing_utility_candidates": float(indices.shape[1]),
    })
    rho_sum, valid_images = within_image_spearman(candidate_scores.detach(), utility)
    metrics["routing_sampled_spearman_sum"] = rho_sum
    metrics["routing_sampled_spearman_images"] = float(valid_images)
    metrics["routing_sampled_spearman"] = rho_sum / max(1, valid_images)
    positive = utility.clamp_min(0)
    denominator = positive.sum(dim=1)
    valid = denominator > 0
    capture = positive[:, :selected_count].sum(dim=1) / denominator.clamp_min(1e-12)
    metrics["routing_sampled_positive_utility_capture"] = float(
        capture[valid].mean()) if bool(valid.any()) else 0.0
    metrics["routing_sampled_positive_utility_capture_sum"] = float(capture[valid].sum())
    metrics["routing_sampled_positive_utility_images"] = float(valid.sum())
    if explored.shape[1]:
        metrics["routing_exploration_score_mean"] = float(
            candidate_scores[:, selected_count:].detach().mean())
        metrics["routing_exploration_utility_mean"] = float(utility[:, selected_count:].mean())
        strata = outputs["exploration_strata"]
        for index in range(EXPLORATION_STRATA):
            metrics[f"routing_exploration_stratum_{index}_tiles"] = float(
                (strata == index).sum(dim=1).float().mean())
    return loss, metrics


def finalize_routing_metrics(metrics: dict[str, float]) -> None:
    """Aggregate correlation and observed capture over their valid images.

    :param metrics: Aggregated batch metrics, updated in place.
    """
    if "routing_sampled_spearman_images" in metrics:
        count = metrics["routing_sampled_spearman_images"]
        metrics["routing_sampled_spearman"] = (
            metrics["routing_sampled_spearman_sum"] / count if count else 0.0)
    if "routing_sampled_positive_utility_images" in metrics:
        count = metrics["routing_sampled_positive_utility_images"]
        metrics["routing_sampled_positive_utility_capture"] = (
            metrics["routing_sampled_positive_utility_capture_sum"] / count if count else 0.0)
