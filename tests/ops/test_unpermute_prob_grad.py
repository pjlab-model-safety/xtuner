# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace

import pytest
import torch
from torch import Tensor

from xtuner.v1.ops.moe.cuda import permute_unpermute as ops


class TestUnpermuteGrad:
    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_native_weights_only(self) -> None:
        pytest.importorskip("grouped_gemm.backend")
        x = torch.ones(2, 128, device="cuda", dtype=torch.bfloat16)
        rows = torch.tensor([1, -1, 0], device="cuda", dtype=torch.int32)
        weights = torch.ones(3, 1, device="cuda", requires_grad=True)
        ops.cuda_token_unpermute(x, rows, weights).sum().backward()
        torch.testing.assert_close(weights.grad, torch.tensor([[128.0], [0.0], [128.0]], device="cuda"))

    @pytest.mark.parametrize(("need_x", "need_weights"), [(False, True), (True, False), (True, True)])
    def test_independent_gradients(self, monkeypatch: pytest.MonkeyPatch, need_x: bool, need_weights: bool) -> None:
        def backward(dy: Tensor, x: Tensor, rows: Tensor, weights: Tensor) -> tuple[Tensor, Tensor]:
            return dy * weights, (dy * x).sum(dim=1, keepdim=True)

        backend = SimpleNamespace(unpermute=lambda x, rows, weights, n, k: x * weights, unpermute_bwd=backward)
        monkeypatch.setattr(ops, "backend", backend)
        x = torch.randn(3, 128, requires_grad=need_x)
        weights = torch.randn(3, 1, requires_grad=need_weights)
        dy = torch.randn_like(x)
        ops.cuda_token_unpermute(x, torch.arange(3, dtype=torch.int32), weights).backward(dy)
        torch.testing.assert_close(x.grad, dy * weights if need_x else None)
        torch.testing.assert_close(weights.grad, (dy * x).sum(dim=1, keepdim=True) if need_weights else None)
