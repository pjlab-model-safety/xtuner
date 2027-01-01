# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from xtuner.v1.ops.moe.cuda import permute_unpermute as ops


class TestPermuteFakeShapes:
    @pytest.mark.parametrize("count", [0, 112, 28])
    def test_weighted(self, count: int) -> None:
        with FakeTensorMode():
            x = torch.empty(14, 128, dtype=torch.bfloat16, requires_grad=True)
            ids = torch.empty(14, 8, dtype=torch.int32)
            weights = torch.empty(ids.shape, requires_grad=True)
            valid = count or ids.numel()
            routed, rows = ops.cuda_token_permute(
                x, ids, num_out_tokens=count, num_negative_one_in_indices=ids.numel() - valid
            )
            assert routed.shape == (valid, 128)
            assert rows.shape == (ids.numel(),)
            output = ops.cuda_token_unpermute(routed, rows, weights)
            assert output.shape == x.shape
            dx, dw = ops._unpermute_bwd(output, routed, rows, weights)
            assert dx.shape == routed.shape and dx.dtype == x.dtype
            assert dw.shape == weights.shape and dw.dtype == torch.float32
            output.sum().backward()
            assert x.grad is not None and weights.grad is not None

    def test_unweighted_backward(self) -> None:
        with FakeTensorMode():
            x = torch.empty(3, 128, requires_grad=True)
            rows = torch.empty(3, dtype=torch.int32)
            output = ops.cuda_token_unpermute(x, rows)
            output.sum().backward()
            assert x.grad is not None and x.grad.shape == x.shape
            _, dw = ops._unpermute_bwd(output, x, rows)
            assert dw.shape == (3, 1)
