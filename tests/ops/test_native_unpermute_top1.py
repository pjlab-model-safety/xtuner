# Copyright (c) OpenMMLab. All rights reserved.
from types import SimpleNamespace

import pytest
import torch
from torch import Tensor

from xtuner.v1.ops.moe.cuda import permute_unpermute as ops


class TestNativeUnpermuteTop1:
    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_native_round_trip(self) -> None:
        pytest.importorskip("grouped_gemm.backend")
        x = torch.randn(3, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        ids = torch.tensor([1, -1, 0], device="cuda", dtype=torch.int32)
        routed, rows = ops.cuda_token_permute(x, ids, num_out_tokens=2, num_negative_one_in_indices=1)
        output = ops.cuda_token_unpermute(routed, rows)
        mask = ids[:, None] == -1
        torch.testing.assert_close(output, x.masked_fill(mask, 0))
        grad = torch.randn_like(x)
        output.backward(grad)
        torch.testing.assert_close(x.grad, grad.masked_fill(mask, 0))

    def test_partial_mask(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def forward(x: Tensor, rows: Tensor, weights: Tensor, n: int, k: int) -> Tensor:
            assert n == 3 and k == 1 and weights.numel() == 0
            return x[rows].masked_fill(rows[:, None] == -1, 0)

        def backward(dy: Tensor, x: Tensor, rows: Tensor, weights: Tensor) -> tuple[Tensor, Tensor]:
            torch.testing.assert_close(weights, torch.ones(3, 1))
            return dy[[2, 0]], torch.zeros_like(weights)

        monkeypatch.setattr(ops, "backend", SimpleNamespace(unpermute=forward, unpermute_bwd=backward))
        x = torch.randn(2, 128, requires_grad=True)
        output = ops.cuda_token_unpermute(x, torch.tensor([1, -1, 0], dtype=torch.int32))
        torch.testing.assert_close(output, torch.stack([x[1], torch.zeros_like(x[0]), x[0]]))
        grad = torch.randn_like(output)
        output.backward(grad)
        torch.testing.assert_close(x.grad, grad[[2, 0]])
