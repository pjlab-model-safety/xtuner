"""Compose model two-stage HF loading tests.

Coverage map:
- TestComposeHFLoading
  - test_materialize_prepared_hf_forwards_device_to_every_submodel
"""

from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, patch

import torch

from transformers.utils.hub import get_checkpoint_shard_files
from xtuner.v1.model.base import BaseModel
from xtuner.v1.model.compose.base import BaseComposeModel


class TestHFShardIndex:
    def test_transformers_reads_module_and_merged_indexes(self, tmp_path: Path) -> None:
        module = MagicMock()
        expected = {}

        def save(path: Path, dtype: torch.dtype, prefix: str) -> None:
            weights = {prefix: f"{prefix}.safetensors"}
            BaseModel._write_hf_index_and_config(module, path, weights)
            _, metadata = get_checkpoint_shard_files(str(path), str(path / "model.safetensors.index.json"))
            assert metadata["weight_map"] == weights
            expected.update(weights)

        module.save_hf.side_effect = save
        compose = SimpleNamespace(language_model=module, vision_tower=module, multi_modal_projector=module)
        with patch("torch.distributed.get_rank", return_value=0), patch("torch.distributed.barrier"):
            BaseComposeModel.save_hf(compose, tmp_path)  # type: ignore[arg-type]
        _, metadata = get_checkpoint_shard_files(str(tmp_path), str(tmp_path / "model.safetensors.index.json"))
        assert len(expected) == 3
        assert metadata["weight_map"] == expected


class TestComposeHFLoading(TestCase):
    """BaseComposeModel 两阶段加载的子模型转发行为。"""

    def test_materialize_prepared_hf_forwards_device_to_every_submodel(self) -> None:
        # 行为:materialize_prepared_hf 将 device 与各子模型专属的 prepared
        # 数据转发给全部三个子模型。
        compose = SimpleNamespace(
            language_model=MagicMock(),
            vision_tower=MagicMock(),
            multi_modal_projector=MagicMock(),
        )
        prepared = {
            "language_model": object(),
            "vision_tower": object(),
            "multi_modal_projector": object(),
        }

        BaseComposeModel.materialize_prepared_hf(compose, prepared, device="cpu")  # type: ignore[arg-type]

        compose.language_model.materialize_prepared_hf.assert_called_once_with(
            prepared["language_model"], device="cpu"
        )
        compose.vision_tower.materialize_prepared_hf.assert_called_once_with(prepared["vision_tower"], device="cpu")
        compose.multi_modal_projector.materialize_prepared_hf.assert_called_once_with(
            prepared["multi_modal_projector"], device="cpu"
        )
