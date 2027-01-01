# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch

from xtuner.v1.ops.moe.cuda.permute_unpermute import cuda_token_permute_torch, cuda_token_unpermute_torch


class TestTorchTokenPermute:
    @pytest.mark.parametrize("ids", [[1, -1, 0], [-1, 0, 1], [1, 0, -1], [-1, -1], [], [1, 0]])
    def test_unweighted_top1(self, ids: list[int]) -> None:
        indices = torch.tensor(ids, dtype=torch.int32)
        hidden = torch.randn(len(ids), 4, requires_grad=True)
        masked = ids.count(-1)
        routed, rows = cuda_token_permute_torch(
            hidden, indices, num_out_tokens=len(ids) - masked, num_negative_one_in_indices=masked
        )
        output = cuda_token_unpermute_torch(routed, rows)
        mask = indices[:, None] == -1
        torch.testing.assert_close(output, hidden.masked_fill(mask, 0))
        grad = torch.randn_like(hidden)
        output.backward(grad)
        torch.testing.assert_close(hidden.grad, grad.masked_fill(mask, 0))

    @pytest.mark.parametrize(
        ("indices", "slots"),
        [
            (torch.tensor([[2, -1, 0], [-1, 2, 1], [0, -1, -1]]), [2, 6, 5, 0, 4]),
            (torch.tensor([1, -1, 0, 1]), [2, 0, 3]),
            (torch.tensor([[-1, -1], [-1, -1]]), []),
            (torch.empty((0, 2), dtype=torch.int32), []),
            (torch.tensor([[1, 0], [0, 1]]), [1, 2, 0, 3]),
            (torch.tensor([1, 0, 1]), [1, 0, 2]),
        ],
    )
    def test_weighted_unpermute(self, indices: torch.Tensor, slots: list[int]) -> None:
        routes = indices if indices.ndim == 2 else indices.unsqueeze(1)
        hidden = torch.randn(routes.size(0), 4, requires_grad=True)
        weights = torch.randn(routes.shape, requires_grad=True)
        counts = {
            "num_out_tokens": len(slots),
            "num_negative_one_in_indices": indices.numel() - len(slots),
        }
        if indices.ndim == 1 and len(slots) == indices.numel():
            counts = {}  # Ordinary top-1 dispatch uses the defaults.
        permuted, row_map = cuda_token_permute_torch(hidden, indices.int(), **counts)
        expected_slots = torch.tensor(slots, dtype=torch.long)
        if routes.size(1) == 1:
            assert row_map.numel() == indices.numel()
            torch.testing.assert_close(row_map[: len(slots)], expected_slots)
        else:
            torch.testing.assert_close(row_map, expected_slots)
        torch.testing.assert_close(permuted, hidden[expected_slots // routes.size(1)])

        # Give each expert a distinct scale, then compare with a dense masked computation.
        scales = routes.flatten()[expected_slots] + 2
        actual = cuda_token_unpermute_torch(permuted * scales[:, None], row_map, weights)
        dense_scales = (routes + 2).masked_fill(routes == -1, 0)
        expected = (hidden[:, None, :] * dense_scales[..., None] * weights[..., None]).sum(dim=1)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual.sum(), (hidden, weights)),
            torch.autograd.grad(expected.sum(), (hidden, weights)),
        )
