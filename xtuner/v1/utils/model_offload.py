"""Device moves that retain Module/FSDP move hooks and bound pinned CPU storage."""

import weakref
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
from torch import nn
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor

from xtuner.v1.float8.fsdp_utils import WeightWithDynamicTilewiseFloat8CastTensor

from .pinned_memory import allocate_pinned_like


def offload_to_pinned_cpu(module: nn.Module) -> None:
    """Move CUDA parameters and buffers into bounded pinned CPU destinations.

    Keep Module._apply responsible for Parameter/gradient identity and FSDP hooks.
    CUDA copies remain nonblocking; the caller must synchronize exactly as after
    Module.to(cpu, non_blocking=True). Unsupported tensor subclasses/layouts use
    the original Tensor.to path rather than losing their representation.

    Args:
        module (nn.Module): Model to move, including any fully_shard children.
    """
    fsdp_params: dict[int, Any] = {}
    for child in module.modules():
        if isinstance(child, FSDPModule):
            # Match FSDPModule._apply: plan only after its sharded parameters are registered.
            child.reshard()
            group = child._get_fsdp_state()._fsdp_param_group
            if group is not None:
                with torch.no_grad():
                    for sharded in group.fsdp_params:
                        # HF loading can materialize ordinary descendants with recurse=False,
                        # bypassing the owning FSDP parent's _apply hook. Refresh before reading
                        # the padded backing: it may still be meta or refer to old CUDA storage.
                        sharded.reset_sharded_param()
                        fsdp_params[id(sharded.sharded_param)] = sharded

    tensors: dict[int, torch.Tensor] = {}
    for param in module.parameters():
        tensors[id(param)] = param
        if param.grad is not None:
            tensors[id(param.grad)] = param.grad
    for buffer in module.buffers():
        # Preserve the original autograd behavior for the unusual differentiable-buffer case.
        if not buffer.requires_grad:
            tensors[id(buffer)] = buffer

    sources: list[torch.Tensor] = []
    selected: list[tuple[int, torch.Tensor, torch.Tensor]] = []
    for identity, tensor in tensors.items():
        local = tensor._local_tensor if isinstance(tensor, DTensor) else tensor
        fsdp_param = fsdp_params.get(identity)
        tilewise = type(local) is WeightWithDynamicTilewiseFloat8CastTensor
        source = local._tensor if tilewise else local
        if not _is_plain_cuda_tensor(source):
            continue
        if fsdp_param is not None:
            if tilewise:
                # FSDP rebuilds wrapper backing from the local view and re-pads uneven shards outside the pool.
                if local.shape != fsdp_param.padded_sharded_param_size:
                    continue
            else:
                # Plain shards must retain their padded backing, even when the visible slice is empty.
                source = fsdp_param._sharded_param_data.view(fsdp_param.padded_sharded_param_size)
        sources.append(source)
        selected.append((identity, tensor, local))

    destinations = allocate_pinned_like(sources, copy_non_blocking=True)
    converted: dict[int, torch.Tensor] = {}
    padded: dict[int, torch.Tensor] = {}
    with torch.no_grad():
        for (identity, tensor, local), destination in zip(selected, destinations):
            fsdp_param = fsdp_params.get(identity)
            view = destination
            if type(local) is WeightWithDynamicTilewiseFloat8CastTensor:
                # Match the wrapper's _to_copy: dynamic scales and cast weights are recomputed on device.
                view = WeightWithDynamicTilewiseFloat8CastTensor(destination, local._dtype, local._ori_shape)
            elif fsdp_param is not None:
                padded[identity] = destination.view(-1)
                dim = fsdp_param.fsdp_placement.dim
                view = destination.narrow(dim, 0, local.shape[dim])
            converted[identity] = (
                DTensor(view, tensor._spec, requires_grad=False) if isinstance(tensor, DTensor) else view
            )

    def convert(tensor: torch.Tensor) -> torch.Tensor:
        identity = id(tensor)
        target = converted.get(identity)
        if target is None:
            return tensor.to(device="cpu", non_blocking=True)
        if identity in padded:
            # reset_sharded_param recognizes this exact backing and keeps the narrow logical DTensor view.
            # Do this only as _apply reaches the parameter, not while preallocating destinations.
            fsdp_params[identity]._sharded_param_data = padded[identity]
        return target

    with swap_traced_parameters():
        module._apply(convert)


_swap_tensors = torch.utils.swap_tensors


def _swap_tensors_of_traced(t1: torch.Tensor, t2: torch.Tensor) -> None:
    getweakrefs = weakref.getweakrefs
    setattr(weakref, "getweakrefs", lambda tensor: [] if tensor is t1 or tensor is t2 else getweakrefs(tensor))
    try:
        _swap_tensors(t1, t2)
    finally:
        setattr(weakref, "getweakrefs", getweakrefs)


@contextmanager
def swap_traced_parameters() -> Iterator[None]:
    """Let Module._apply swap parameters that torch.compile has traced.

    Dynamo's fake tensor conversion keeps a weak reference to every parameter it
    traces (pytorch/pytorch#170770). Module._apply moves DTensor parameters with
    torch.utils.swap_tensors, which refuses tensors holding weak references, so
    moving a compiled model fails with "_apply(): Couldn't swap ...". A device move
    keeps the shape, stride and dtype the traced memo records and keeps the
    parameter object, so the weakref guard is dropped for the tensors being
    swapped; other guards of swap_tensors stay in force.

    Yields:
        None: While the context is active, Module._apply and FSDP move hooks
            can swap traced parameters.
    """
    setattr(torch.utils, "swap_tensors", _swap_tensors_of_traced)
    try:
        yield
    finally:
        setattr(torch.utils, "swap_tensors", _swap_tensors)


def _is_cuda_tensor(tensor: torch.Tensor) -> bool:
    return tensor.device.type == "cuda"


def _is_plain_cuda_tensor(tensor: torch.Tensor) -> bool:
    return (
        _is_cuda_tensor(tensor)
        and type(tensor) in (torch.Tensor, nn.Parameter)
        and tensor.layout == torch.strided
        and not tensor.is_quantized
    )
