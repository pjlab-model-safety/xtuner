from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from torch.distributed.device_mesh import DeviceMesh

from xtuner.v1.data_proto.rl_data import RolloutState, Status, discard_rollout_state, validate_train_group
from xtuner.v1.model.dense.qwen3 import Qwen3Dense0P6BConfig
from xtuner.v1.rl.distillation import DistillationTrainerAdapter
from xtuner.v1.rl.loss import BaseRLLossConfig, BaseRLLossKwargs, DistillationLossConfig, GRPOLossConfig
from xtuner.v1.rl.rollout_is import RolloutImportanceSampling
from xtuner.v1.rl.trainer.actor_worker import ActorSnapshot
from xtuner.v1.rl.trainer.controller import TrainingController
from xtuner.v1.rl.trainer.pack import RankPlan
from xtuner.v1.rl.trainer.train_batch import TrainBatch
from xtuner.v1.rl.trainer.worker import TrainBatchAttr


class TestRolloutFields:
    def test_owned_copy(self) -> None:
        source = np.arange(10, dtype=np.uint8)
        state = _state(age=source[::2], index=source[:5], flag=[True, False, True, False, True])
        source.fill(99)
        fields = state.aux_token_fields
        assert fields is not None and fields["age"].flags.c_contiguous
        np.testing.assert_array_equal(fields["age"], [0, 2, 4, 6, 8])
        np.testing.assert_array_equal(fields["index"], [0, 1, 2, 3, 4])
        assert fields["flag"].dtype == np.bool_

    @pytest.mark.parametrize(
        "invalid",
        [
            {"": np.zeros(4)},
            {7: np.zeros(4)},
            {"bad": np.zeros(5)},
            {"bad": np.zeros((1, 4))},
            *[{"bad": np.zeros(4, dtype=dtype)} for dtype in (np.uint16, np.complex64, "V1")],
        ],
    )
    def test_atomic_publish(self, invalid: dict) -> None:
        state = _state(age=np.arange(5))
        original = state.model_copy(deep=True)
        with pytest.raises(ValueError):
            state.set_training_fields(
                input_ids=[1, 2, 3, 4],
                labels=[-100, 2, 3, 4],
                logprobs=None,
                aux_token_fields={"ok": [1] * 4, **invalid},
            )
        assert state.input_ids == original.input_ids and state.labels == original.labels
        assert state.logprobs == original.logprobs and state.num_tokens == original.num_tokens
        assert state.train_meta == original.train_meta
        assert state.aux_token_fields is not None and set(state.aux_token_fields) == {"age"}
        np.testing.assert_array_equal(state.aux_token_fields["age"], np.arange(5))

    def test_tampering(self) -> None:
        state = _state(age=np.arange(5))
        validate_train_group([state], task_name="math")
        state.aux_token_fields = {"age": np.arange(3)}
        with pytest.raises(ValueError):
            state.validate_training()
        with pytest.raises(ValueError):
            validate_train_group([state], task_name="math")

    def test_restore_replay_state_without_aux_fields(self) -> None:
        saved = _state().__getstate__()
        saved["__dict__"].pop("aux_token_fields")
        restored = RolloutState.__new__(RolloutState)
        restored.__setstate__(saved)
        assert restored.aux_token_fields is None
        restored.validate_training()

    def test_cleanup(self) -> None:
        state = _state(age=np.arange(5))
        assert state.input_ids is not None and state.labels is not None
        state.set_training_fields(input_ids=state.input_ids, labels=state.labels, logprobs=None, aux_token_fields=None)
        assert state.aux_token_fields is None
        for clear in (RolloutState.reset_response, discard_rollout_state):
            state = _state(age=np.arange(5))
            clear(state)
            assert state.aux_token_fields is None and state.train_meta is None


class TestBatchFields:
    def test_controller_and_empty_rank(self) -> None:
        names = ("bool", "uint8", "int8", "int16", "int32", "int64", "float16", "float32", "float64")
        fields = {name: np.ones(5, dtype=name) for name in names}
        states = [_state(1, **fields), _state(2, **fields)]
        attrs = _attrs(states)
        assert attrs["aux_token_field_dtypes"] == {name: name for name in names}
        empty = _batch([], attrs).materialize(()).full_data["aux_token_fields"]
        packed = _batch(states, attrs).materialize((0, 1), pad_to=8).full_data["aux_token_fields"]
        for name in names:
            dtype = getattr(torch, name)
            torch.testing.assert_close(empty[name], torch.zeros((1, 10), dtype=dtype))
            torch.testing.assert_close(packed[name], torch.ones((1, 8), dtype=dtype))

    def test_without_fields(self) -> None:
        states = [_state()]
        attrs = _attrs(states)
        assert "aux_token_field_dtypes" not in attrs
        batch = _batch(states, attrs)
        batch.set_advantages([1.0])
        data = batch.materialize((0,)).full_data
        assert "aux_token_fields" not in data and "aux_token_fields" not in batch.materialize(()).full_data
        cfg = GRPOLossConfig(policy_loss_cfg={"loss_type": "vanilla"})
        first, second = cfg.build(data, device="cpu"), cfg.build(data, device="cpu")
        assert first is not None and second is not None
        first.loss_kwargs.aux_token_fields["age"] = torch.zeros((1, 10))
        assert second.loss_kwargs.aux_token_fields == {}

    @pytest.mark.parametrize("other", [{}, {"other": np.zeros(5, np.uint8)}, {"age": np.zeros(5, np.int16)}])
    def test_schema_mismatch(self, other: dict) -> None:
        states = [_state(1, age=np.zeros(5, np.uint8)), _state(2, **other)]
        with pytest.raises(ValueError, match="rollout_id=2"):
            _attrs(states)
        with pytest.raises(ValueError, match="rollout_id=2"):
            _batch(states)

    @pytest.mark.parametrize("schema", [{}, {"age": "int16"}, {"age": "uint8", "flag": "bool"}])
    def test_declared_schema(self, schema: dict[str, str]) -> None:
        states = [_state(3, age=np.zeros(5, np.uint8))]
        attrs = _attrs(states)
        attrs["aux_token_field_dtypes"] = schema
        with pytest.raises(ValueError, match="rollout_id=3"):
            _batch(states, attrs)

    def test_reordered_pack(self) -> None:
        first = _state(1, age=np.array([9, 1, 2, 3, 4], np.uint8))
        second = _state(2, length=4, age=np.array([8, 5, 6, 7], np.uint8))
        batch = _batch([first, second])
        data = batch.materialize((1, 0)).full_data
        assert data["shifted_labels"].tolist() == [[-100, 22, 23, -100, 12, 13, 14, -100, -100, -100]]
        expected = torch.tensor([[5, 6, 7, 1, 2, 3, 4, 0, 0, 0]], dtype=torch.uint8)
        torch.testing.assert_close(data["aux_token_fields"]["age"], expected)
        assert batch.materialize((0,), pad_to=5).full_data["aux_token_fields"]["age"].tolist() == [[1, 2, 3, 4, 0]]

    def test_name_collisions(self) -> None:
        names = ("labels", "shifted_labels", "advantages", "rollout_logprobs")
        state = _state(**{name: np.arange(5, dtype=np.int16) for name in names})
        assert state.labels == [-100, -100, 12, 13, 14]
        batch = _batch([state])
        batch.set_advantages([3.0])
        data = batch.materialize((0,), pad_to=4).full_data
        assert "labels" not in data
        assert data["shifted_labels"].tolist() == [[-100, 12, 13, 14]]
        assert data["advantages"].tolist() == [[0.0, 3.0, 3.0, 3.0]]
        assert data["rollout_logprobs"].tolist() == [[0.0, -1.0, -1.0, -1.0]]
        for name in names:
            torch.testing.assert_close(data["aux_token_fields"][name], torch.tensor([[1, 2, 3, 4]], dtype=torch.int16))


class TestLossFields:
    def test_rollout_is_hooks_receive_aux_fields(self) -> None:
        calls: list = []

        class Recording(RolloutImportanceSampling):
            def record_ratio(
                self,
                old_log_prob: torch.Tensor,
                rollout_log_prob: torch.Tensor,
                response_mask: torch.Tensor,
                aux_token_fields: dict[str, torch.Tensor] | None = None,
            ) -> None:
                calls.append(aux_token_fields)

        labels = torch.tensor([[-100, 2, 3, 4]])
        aux = {"age": torch.tensor([[0, 1, 2, 3]], dtype=torch.uint8)}
        cfg = GRPOLossConfig(policy_loss_cfg={"loss_type": "vanilla"}, rollout_is=Recording())
        ctx = cfg.build(
            {
                "shifted_labels": labels,
                "advantages": torch.zeros_like(labels, dtype=torch.float32),
                "old_logprobs": torch.zeros_like(labels, dtype=torch.float32),
                "rollout_logprobs": torch.zeros_like(labels, dtype=torch.float32),
                "aux_token_fields": aux,
            },
            device="cpu",
        )
        assert ctx is not None

        ctx.compute_rollout_is(None, torch.tensor([4], dtype=torch.int32))  # type: ignore[arg-type]

        assert calls == [aux]

    @pytest.mark.parametrize("config", [GRPOLossConfig, DistillationLossConfig])
    def test_build_and_snapshot(self, config: type[BaseRLLossConfig]) -> None:
        batch = _batch([_state(age=np.arange(5, dtype=np.uint8))])
        batch.set_advantages([1.0])
        data = batch.materialize((0,), pad_to=4).full_data
        ctx = config(policy_loss_cfg={"loss_type": "vanilla"}).build(data, device="cpu")
        assert ctx is not None
        expected = torch.tensor([[1, 2, 3, 4]], dtype=torch.uint8)
        torch.testing.assert_close(ctx.loss_kwargs.aux_token_fields["age"], expected)
        labels = torch.tensor([[-100, -100, 13, 14]])
        ctx.bind_actor_snapshot(ActorSnapshot(labels, torch.zeros(1, 4), None, None, None, None))
        torch.testing.assert_close(ctx.loss_kwargs.shifted_labels, labels)
        torch.testing.assert_close(ctx.loss_kwargs.aux_token_fields["age"], expected)

    @pytest.mark.parametrize("rank", [0, 1])
    def test_sp_split(self, rank: int) -> None:
        mesh = Mock(spec=DeviceMesh)
        mesh.size.return_value = 2
        with patch("torch.distributed.get_rank", return_value=rank):
            local = _kwargs().sp_split(mesh)
        for key, value in _kwargs().aux_token_fields.items():
            expected = torch.cat([value, value.new_zeros((1, 1))], dim=1).chunk(2, dim=1)[rank]
            torch.testing.assert_close(local.aux_token_fields[key], expected)

    @pytest.mark.parametrize("change", ["name", "dtype"])
    def test_cat_rejects_inconsistent_fields(self, change: str) -> None:
        chunks = _kwargs().chunk(2)
        fields = chunks[-1].aux_token_fields
        if change == "name":
            fields["turn"] = fields.pop("age")
        else:
            fields["age"] = fields["age"].long()
        with pytest.raises(ValueError, match="aux_token_fields"):
            BaseRLLossKwargs.cat(chunks)

    def test_chunk_cat_and_to(self) -> None:
        kwargs = _kwargs()
        chunks = kwargs.chunk(2)
        assert len(chunks) == 3
        assert kwargs.aux_token_fields["age"].shape == (1, 5)
        for i, chunk in enumerate(chunks):
            for key, value in kwargs.aux_token_fields.items():
                torch.testing.assert_close(chunk.aux_token_fields[key], value[:, 2 * i : 2 * i + 2])
        merged = BaseRLLossKwargs.cat(chunks)
        torch.testing.assert_close(merged.aux_token_fields, kwargs.aux_token_fields)
        moved = merged.to(torch.device("meta"))
        for key, value in kwargs.aux_token_fields.items():
            field = moved.aux_token_fields[key]
            assert field.device.type == "meta" and field.dtype == value.dtype and field.shape == value.shape


def _state(uid: int = 1, *, length: int = 5, **fields: list | np.ndarray) -> RolloutState:
    ids = list(range(uid * 10, uid * 10 + length))
    state = RolloutState(
        rollout_id=uid,
        message=[],
        prompt_ids=ids[:2],
        response_ids=ids[2:],
        response_model_steps=[1] * (length - 2),
        reward={"score": 1.0},
        status=Status.COMPLETED,
    )
    state.set_training_fields(
        input_ids=ids,
        labels=[-100, -100, *ids[2:]],
        logprobs=[0.0, 0.0] + [-1.0] * (length - 2),
        aux_token_fields=fields or None,
    )
    return state


def _attrs(states: list[RolloutState]) -> TrainBatchAttr:
    return TrainingController(workers=[])._prepare_rollout_items([states], rollout_idx=0)["batch_attr"]


def _batch(states: list[RolloutState], attrs: TrainBatchAttr | None = None) -> TrainBatch:
    indices = tuple(range(len(states)))
    if attrs is None:
        attrs = TrainBatchAttr(
            rollout_idx=0, use_3d_position_ids=False, pack_loss_keys=["rollout_logprobs"], has_routed_experts=False
        )
    return TrainBatch(
        states,
        RankPlan(global_indices=indices, steps=((indices,),)),
        attrs,
        DistillationTrainerAdapter(None),
        pack_max_length=10,
        model_cfg=Qwen3Dense0P6BConfig(),
        teacher_loss_keys=[],
        distillation_config=None,
    )


def _kwargs() -> BaseRLLossKwargs:
    return BaseRLLossKwargs(
        shifted_labels=torch.tensor([[-100, 2, 3, 4, 5]]),
        advantages=torch.ones(1, 5),
        aux_token_fields={
            "age": torch.tensor([[0, 1, 2, 3, 4]], dtype=torch.uint8),
            "flag": torch.tensor([[True, False, True, False, True]]),
            "index": torch.tensor([[10, 11, 12, 13, 14]]),
        },
    )
