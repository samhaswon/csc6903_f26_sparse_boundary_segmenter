"""L2 gradient clipping with optional isolation of the decoder's router head."""

from __future__ import annotations

import torch
from torch import nn


def clipping_parameter_groups(model: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Partition currently trainable parameters by router module ownership.

    :param model: Underlying segmenter, without DDP or compile wrappers.
    :return: Disjoint router-head and remaining trainable parameter lists.
    """
    parameters = tuple(model.parameters())
    model_ids = {id(parameter) for parameter in parameters}
    router_ids = {id(parameter) for parameter in model.decoder.router.parameters()}
    if not router_ids <= model_ids:
        raise ValueError("Router head contains parameters outside the model")

    router: list[nn.Parameter] = []
    nonrouter: list[nn.Parameter] = []
    for parameter in parameters:
        if parameter.requires_grad:
            group = router if id(parameter) in router_ids else nonrouter
            group.append(parameter)

    assigned_ids = [id(parameter) for parameter in (*router, *nonrouter)]
    trainable_ids = {id(parameter) for parameter in parameters if parameter.requires_grad}
    if len(assigned_ids) != len(set(assigned_ids)) or set(assigned_ids) != trainable_ids:
        raise ValueError("Every trainable parameter must belong to exactly one clipping group")
    return router, nonrouter


def clip_model_gradients(model: nn.Module, max_norm: float, mode: str) -> None:
    """Clip existing gradients in place at the optimizer-step boundary.

    Rebuild membership to respect staged freezing and unfreezing. PyTorch skips
    missing gradients and handles empty groups. Only parameter references are stored.
    Separate clipping permits a combined norm of up to sqrt(2) * max_norm.

    :param model: Underlying segmenter, without DDP or compile wrappers.
    :param max_norm: L2 norm cap for the global group or each separate group.
    :param mode: ``global`` or ``separate_router``.
    """
    if mode == "global":
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    elif mode == "separate_router":
        router, nonrouter = clipping_parameter_groups(model)
        torch.nn.utils.clip_grad_norm_(router, max_norm, norm_type=2.0)
        torch.nn.utils.clip_grad_norm_(nonrouter, max_norm, norm_type=2.0)
    else:
        raise ValueError(f"Unknown gradient clipping mode: {mode!r}")
