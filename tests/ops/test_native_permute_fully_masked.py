# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch

from xtuner.v1.ops.moe.cuda.permute_unpermute import cuda_token_permute, cuda_token_unpermute


class TestNativePermuteFullyMasked:
    @pytest.mark.parametrize("num_tokens", [0, 14])
    @pytest.mark.parametrize("weight_grad", [True, False])
    def test_weighted_round_trip(self, num_tokens: int, weight_grad: bool) -> None:
        hidden = torch.randn(num_tokens, 128, dtype=torch.bfloat16, requires_grad=True)
        ids = torch.full((num_tokens, 8), -1)
        weights = torch.ones(ids.shape, requires_grad=weight_grad)
        routed, rows = cuda_token_permute(hidden, ids, num_out_tokens=0, num_negative_one_in_indices=ids.numel())
        assert routed.shape == (0, 128)
        if num_tokens:
            torch.testing.assert_close(rows, torch.full((ids.numel(),), -1, dtype=torch.int32))

        output = cuda_token_unpermute(routed, rows, weights)
        torch.testing.assert_close(output, torch.zeros_like(hidden))
        output.sum().backward()
        torch.testing.assert_close(hidden.grad, torch.zeros_like(hidden))
        if weight_grad:
            torch.testing.assert_close(weights.grad, torch.zeros_like(weights))
        else:
            assert weights.grad is None

    def test_only_weights_require_grad(self) -> None:
        routed = torch.empty(0, 128, dtype=torch.bfloat16)
        rows = torch.full((112,), -1, dtype=torch.int32)
        weights = torch.ones(14, 8, requires_grad=True)
        output = cuda_token_unpermute(routed, rows, weights)
        output.sum().backward()
        torch.testing.assert_close(weights.grad, torch.zeros_like(weights))
        assert output.shape == (14, 128)

    def test_unweighted_top1(self) -> None:
        hidden = torch.randn(3, 128, requires_grad=True)
        ids = torch.full((3,), -1, dtype=torch.int32)
        routed, rows = cuda_token_permute(hidden, ids, num_negative_one_in_indices=ids.numel())
        output = cuda_token_unpermute(routed, rows)
        torch.testing.assert_close(output, torch.zeros_like(hidden))
        output.sum().backward()
        torch.testing.assert_close(hidden.grad, torch.zeros_like(hidden))
