# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
class TestGroupedGemmPermuteStream:
    def test_sort_uses_current_stream(self) -> None:
        backend = pytest.importorskip("grouped_gemm.backend")
        default = torch.cuda.default_stream()
        stream = torch.cuda.Stream()
        with torch.cuda.stream(default):
            x = torch.arange(16, device="cuda", dtype=torch.bfloat16)[:, None].expand(-1, 128).contiguous()
            ids = torch.arange(16, device="cuda", dtype=torch.int32)[:, None]
            reverse = ids.flip(0)
            # Seed the workspace with a valid but different permutation before delaying the default stream.
            _, _, workspace = backend.permute(x, ids, 16, [], 16)
            stream.wait_stream(default)
            torch.cuda._sleep(100_000_000)
        with torch.cuda.stream(stream):
            output, rows, _ = backend.permute(x, reverse, 16, workspace, 16)
        torch.cuda.synchronize()
        torch.testing.assert_close(rows, reverse.flatten())
        torch.testing.assert_close(output, x.flip(0), rtol=0, atol=0)
