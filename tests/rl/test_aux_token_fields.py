"""Optional per-token auxiliary field passthrough through RL packing into loss kwargs.

Covered behavior:
- ``RolloutState.set_training_fields`` validates name, 1-D length, dtype and publishes a
  contiguous copy only after success; ``reset_response`` / ``set_training_fields(None)`` clear it;
  ``validate_training`` rejects tampered fields.
- ``TrainBatch`` shifts aux arrays with the labels/logprobs layout, preserves dtypes,
  concatenates and zero-pads them (including padding-only packs) and fails fast on mismatches.
- ``BaseRLLossConfig.build`` / ``DistillationLossConfig.build`` pass aux fields into loss kwargs;
  ``sp_split`` / ``to`` preserve integer and bool dtypes; snapshot binding keeps aux fields.
- ``TrainingController._prepare_rollout_items`` derives batch-level aux dtypes and rejects
  samples that disagree on keys or dtypes.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from xtuner.v1.data_proto.rl_data import (
    AUX_TOKEN_FIELD_DTYPE_NAMES,
    RolloutState,
    Status,
    discard_rollout_state,
    validate_train_group,
)
from xtuner.v1.rl.distillation import DistillationTrainerAdapter
from xtuner.v1.rl.loss import DistillationLossConfig, GRPOLossConfig
from xtuner.v1.rl.loss.base_loss import BaseRLLossKwargs
from xtuner.v1.rl.rollout_is import RolloutImportanceSampling
from xtuner.v1.rl.trainer.controller import TrainingController
from xtuner.v1.rl.trainer.pack import RankPlan
from xtuner.v1.rl.trainer.train_batch import TrainBatch


def _publish_state(
    *,
    uid: int = 1,
    input_ids: list[int] | None = None,
    labels: list[int] | None = None,
    aux_token_fields: dict[str, list | np.ndarray] | None = None,
    logprobs: list[float] | None = None,
) -> RolloutState:
    ids = input_ids or [10, 11, 20, 21, 22]
    resolved_labels = labels or [-100, -100, 20, 21, 22]
    state = RolloutState(
        rollout_id=uid,
        group_id=1,
        message=[{"role": "user", "content": "prompt"}],
        prompt_ids=ids[:2],
        response="response",
        response_ids=ids[2:],
        reward={"score": 1.0},
        status=Status.COMPLETED,
        finish_reason="stop",
    )
    state.set_training_fields(
        input_ids=ids,
        labels=resolved_labels,
        logprobs=logprobs,
        aux_token_fields=aux_token_fields,
    )
    return state


class TestRolloutStateAuxFields(unittest.TestCase):
    def test_publishes_contiguous_copy_preserving_dtype(self):
        source = np.arange(10, dtype=np.uint8)[::2]
        state = _publish_state(aux_token_fields={"age": source, "flag": [True, False, True, False, True]})

        assert state.aux_token_fields is not None
        age = state.aux_token_fields["age"]
        self.assertEqual(age.dtype, np.dtype(np.uint8))
        np.testing.assert_array_equal(age, [0, 2, 4, 6, 8])
        self.assertTrue(age.flags["C_CONTIGUOUS"])
        self.assertEqual(state.aux_token_fields["flag"].dtype, np.dtype(np.bool_))

        source[:] = 99
        np.testing.assert_array_equal(state.aux_token_fields["age"], [0, 2, 4, 6, 8])

    def test_supports_all_documented_dtypes(self):
        for name in AUX_TOKEN_FIELD_DTYPE_NAMES:
            with self.subTest(dtype=name):
                values = np.zeros(5, dtype=np.dtype(name))
                state = _publish_state(aux_token_fields={"field": values})
                assert state.aux_token_fields is not None
                self.assertEqual(state.aux_token_fields["field"].dtype, np.dtype(name))

    def test_rejects_wrong_length_and_publishes_nothing(self):
        state = _publish_state(aux_token_fields={"age": np.zeros(5, dtype=np.uint8)})
        old_aux = state.aux_token_fields
        old_ids = state.input_ids
        with self.assertRaisesRegex(ValueError, "length mismatch"):
            state.set_training_fields(
                input_ids=[1, 2, 3, 4],
                labels=[-100, -100, 3, 4],
                logprobs=None,
                aux_token_fields={"age": np.array([0, 1, 2, 3, 4], dtype=np.uint8)},
            )
        self.assertIs(state.aux_token_fields, old_aux)
        self.assertEqual(state.input_ids, old_ids)

    def test_rejects_bad_dtype(self):
        for bad in (np.uint16, np.complex64, np.dtype("V1")):
            with self.subTest(dtype=bad):
                state = _publish_state()
                with self.assertRaisesRegex(ValueError, "unsupported dtype"):
                    state.set_training_fields(
                        input_ids=[10, 11, 20, 21, 22],
                        labels=[-100, -100, 20, 21, 22],
                        logprobs=None,
                        aux_token_fields={"age": np.zeros(5, dtype=bad)},
                    )
                self.assertIsNone(state.aux_token_fields)

    def test_rejects_non_1d_and_bad_name(self):
        with self.assertRaisesRegex(ValueError, "must be 1-D"):
            _publish_state(aux_token_fields={"age": np.zeros((1, 5), dtype=np.uint8)})
        for bad_name in ("", 7):
            with self.subTest(name=bad_name):
                with self.assertRaisesRegex(ValueError, "non-empty strings"):
                    _publish_state(aux_token_fields={bad_name: np.zeros(5, dtype=np.uint8)})

    def test_none_clears_previously_published_fields(self):
        state = _publish_state(aux_token_fields={"age": np.zeros(5, dtype=np.uint8)})
        assert state.aux_token_fields is not None
        state.set_training_fields(
            input_ids=state.input_ids, labels=state.labels, logprobs=state.logprobs, aux_token_fields=None
        )
        self.assertIsNone(state.aux_token_fields)

    def test_reset_response_clears_aux_fields(self):
        state = _publish_state(aux_token_fields={"age": np.zeros(5, dtype=np.uint8)})
        state.reset_response()
        self.assertIsNone(state.aux_token_fields)
        self.assertIsNone(state.input_ids)
        self.assertIsNone(state.train_meta)

    def test_validate_training_rejects_tampered_aux_fields(self):
        state = _publish_state(aux_token_fields={"age": np.zeros(5, dtype=np.uint8)})
        state.aux_token_fields = {"age": np.zeros(3, dtype=np.uint8)}
        with self.assertRaisesRegex(ValueError, "length mismatch"):
            state.validate_training()
        with self.assertRaisesRegex(ValueError, "rollout_id=1.*length mismatch"):
            validate_train_group([state], task_name="math")

    def test_discard_rollout_state_clears_aux_fields(self):
        state = _publish_state(aux_token_fields={"age": np.zeros(5, dtype=np.uint8)})
        discard_rollout_state(state)
        self.assertIsNone(state.aux_token_fields)


def _batch_attr(
    *,
    aux_token_field_dtypes: dict[str, str] | None = None,
    prepare_drop_aux_attr: bool = False,
    pack_loss_keys: list[str] | None = None,
):
    attr = {
        "rollout_idx": 0,
        "use_3d_position_ids": False,
        "pack_loss_keys": pack_loss_keys or [],
        "has_routed_experts": False,
    }
    if not prepare_drop_aux_attr:
        attr["aux_token_field_dtypes"] = aux_token_field_dtypes or {}
    return attr


def _make_batch(
    states: list[RolloutState],
    *,
    pack_max_length: int | None = None,
    aux_token_field_dtypes: dict[str, str] | None = None,
    prepare_drop_aux_attr: bool = False,
    pack_loss_keys: list[str] | None = None,
) -> TrainBatch:
    if pack_max_length is None:
        pack_max_length = sum(len(state.labels or []) - 1 for state in states) or 16
    config = SimpleNamespace(
        n_routed_experts=0,
        num_hidden_layers=1,
        num_experts_per_tok=1,
    )
    return TrainBatch(
        states,
        RankPlan(global_indices=tuple(range(len(states))), steps=((tuple(range(len(states))),),)),
        _batch_attr(
            aux_token_field_dtypes=aux_token_field_dtypes,
            prepare_drop_aux_attr=prepare_drop_aux_attr,
            pack_loss_keys=pack_loss_keys,
        ),  # type: ignore[arg-type]
        DistillationTrainerAdapter(None),
        pack_max_length=pack_max_length,
        model_cfg=config,  # type: ignore[arg-type]
        teacher_loss_keys=[],
        distillation_config=None,
    )


class TestTrainBatchAuxFields(unittest.TestCase):
    def test_build_sample_shifts_and_preserves_dtypes(self):
        state = _publish_state(
            aux_token_fields={
                "age": np.array([9, 0, 1, 2, 3], dtype=np.uint8),
                "flag": np.array([True, False, True, False, True], dtype=np.bool_),
                "score": np.array([9.0, 0.5, 1.5, 2.5, 3.5], dtype=np.float16),
            },
            logprobs=[0.0, 0.0, -0.1, -0.2, -0.3],
        )
        batch = _make_batch(
            [state],
            aux_token_field_dtypes={"age": "uint8", "flag": "bool", "score": "float16"},
            pack_loss_keys=["rollout_logprobs"],
        )

        aux = batch._samples[0].aux_token_fields
        assert aux is not None
        self.assertEqual(aux["age"].dtype, torch.uint8)
        self.assertEqual(aux["flag"].dtype, torch.bool)
        self.assertEqual(aux["score"].dtype, torch.float16)
        self.assertEqual(aux["age"].shape, (1, 4))
        self.assertEqual(aux["age"].tolist(), [[0, 1, 2, 3]])
        self.assertEqual(aux["flag"].tolist(), [[False, True, False, True]])
        torch.testing.assert_close(aux["score"], torch.tensor([[0.5, 1.5, 2.5, 3.5]], dtype=torch.float16))

    def test_materialize_concats_and_zero_pads_with_dtype(self):
        first = _publish_state(
            uid=1,
            aux_token_fields={"age": np.array([9, 0, 1, 2, 3], dtype=np.uint8)},
        )
        second = _publish_state(
            uid=2,
            input_ids=[10, 11, 20, 21],
            labels=[-100, -100, 20, 21],
            aux_token_fields={"age": np.array([8, 4, 5, 6], dtype=np.uint8)},
        )
        batch = _make_batch(
            [first, second],
            pack_max_length=10,
            aux_token_field_dtypes={"age": "uint8"},
        )

        pack = batch.materialize((0, 1))

        age = pack.full_data["aux_token_fields"]["age"]
        self.assertEqual(age.dtype, torch.uint8)
        self.assertEqual(age.shape, (1, 10))
        self.assertEqual(age.tolist(), [[0, 1, 2, 3, 4, 5, 6, 0, 0, 0]])

        trimmed = batch.materialize((0,), pad_to=5).full_data["aux_token_fields"]["age"]
        self.assertEqual(trimmed.tolist(), [[0, 1, 2, 3, 0]])

    def test_materialize_padding_only_pack_uses_declared_dtypes(self):
        batch = _make_batch(
            [],
            pack_max_length=8,
            aux_token_field_dtypes={"age": "uint8", "flag": "bool", "idx": "int64"},
        )

        aux = batch.materialize(()).full_data["aux_token_fields"]

        self.assertEqual(aux["age"].dtype, torch.uint8)
        self.assertEqual(aux["age"].shape, (1, 8))
        self.assertEqual(int(aux["age"].abs().sum()), 0)
        self.assertEqual(aux["flag"].dtype, torch.bool)
        self.assertEqual(aux["flag"].shape, (1, 8))
        self.assertFalse(bool(aux["flag"].any()))
        self.assertEqual(aux["idx"].dtype, torch.int64)
        self.assertEqual(aux["idx"].shape, (1, 8))

    def test_missing_field_error_names_field_and_rollout_id(self):
        first = _publish_state(
            uid=1,
            aux_token_fields={"age": np.zeros(5, dtype=np.uint8), "flag": np.ones(5, dtype=np.bool_)},
        )
        second = _publish_state(uid=2, aux_token_fields={"age": np.zeros(5, dtype=np.uint8)})

        with self.assertRaisesRegex(ValueError, "flag.*rollout_id=2"):
            _make_batch(
                [first, second],
                aux_token_field_dtypes={"age": "uint8", "flag": "bool"},
            )

    def test_dtype_mismatch_and_unexpected_field_fail_fast(self):
        state = _publish_state(uid=3, aux_token_fields={"age": np.zeros(5, dtype=np.uint8)})
        with self.assertRaisesRegex(ValueError, "age.*rollout_id=3.*uint8.*int16"):
            _make_batch([state], aux_token_field_dtypes={"age": "int16"})
        with self.assertRaisesRegex(ValueError, "Unexpected aux token field.*age.*rollout_id=3"):
            _make_batch([state], aux_token_field_dtypes={})

    def test_derives_dtypes_when_batch_attr_omits_them(self):
        first = _publish_state(
            uid=1,
            aux_token_fields={"age": np.array([9, 0, 1, 2, 3], dtype=np.uint8)},
        )
        batch = _make_batch([first], prepare_drop_aux_attr=True)

        age = batch.materialize((0,)).full_data["aux_token_fields"]["age"]
        self.assertEqual(age.dtype, torch.uint8)
        self.assertEqual(age.tolist(), [[0, 1, 2, 3]])

        second = _publish_state(uid=2, aux_token_fields={"age": np.zeros(5, dtype=np.int16)})
        with self.assertRaisesRegex(ValueError, "dtypes.*rollout_id=2.*int16"):
            _make_batch([first, second], prepare_drop_aux_attr=True)

    def test_batch_without_aux_fields_unchanged(self):
        batch = _make_batch(
            [_publish_state(logprobs=[0.0, 0.0, -0.1, -0.2, -0.3])],
            pack_loss_keys=["rollout_logprobs"],
        )
        pack = batch.materialize((0,))

        self.assertNotIn("aux_token_fields", pack.full_data)
        self.assertIsNone(batch._samples[0].aux_token_fields)
        self.assertNotIn("aux_token_fields", batch.materialize(()).full_data)


class _FakeMesh:
    def __init__(self, size: int = 2):
        self._size = size

    def size(self) -> int:
        return self._size

    def get_group(self):
        return None


class TestLossAuxFields(unittest.TestCase):
    def _grpo_config(self) -> GRPOLossConfig:
        return GRPOLossConfig(policy_loss_cfg={"loss_type": "vanilla"})

    def test_build_passes_aux_fields_into_kwargs(self):
        labels = torch.tensor([[-100, 2, 3, 4]])
        data = {
            "shifted_labels": labels,
            "advantages": torch.ones_like(labels, dtype=torch.float32),
            "aux_token_fields": {"age": torch.tensor([[1, 2, 3, 4]], dtype=torch.uint8)},
        }

        ctx = self._grpo_config().build(data, device="cpu")

        assert ctx is not None
        self.assertEqual(ctx.loss_kwargs.aux_token_fields["age"].dtype, torch.uint8)
        self.assertEqual(ctx.loss_kwargs.aux_token_fields["age"].tolist(), [[1, 2, 3, 4]])

    def test_build_without_aux_key_keeps_empty_dict(self):
        labels = torch.tensor([[-100, 2, 3]])
        ctx = self._grpo_config().build(
            {"shifted_labels": labels, "advantages": torch.zeros_like(labels, dtype=torch.float32)},
            device="cpu",
        )
        assert ctx is not None
        self.assertEqual(ctx.loss_kwargs.aux_token_fields, {})

    def test_distillation_build_passes_aux_fields(self):
        labels = torch.tensor([[-100, 2, 3]])
        cfg = DistillationLossConfig(
            policy_loss_cfg={"loss_type": "vanilla"},
            loss_mode="k1",
            use_policy_gradient=True,
        )
        ctx = cfg.build(
            {
                "shifted_labels": labels,
                "advantages": torch.zeros_like(labels, dtype=torch.float32),
                "aux_token_fields": {"age": torch.tensor([[1, 2, 3]], dtype=torch.uint8)},
            },
            device="cpu",
        )
        assert ctx is not None
        self.assertEqual(ctx.loss_kwargs.aux_token_fields["age"].tolist(), [[1, 2, 3]])

    def test_bind_actor_snapshot_preserves_aux_fields(self):
        labels = torch.tensor([[-100, 2, 3]])
        ctx = self._grpo_config().build(
            {
                "shifted_labels": labels,
                "advantages": torch.zeros_like(labels, dtype=torch.float32),
                "aux_token_fields": {"age": torch.tensor([[1, 2, 3]], dtype=torch.uint8)},
            },
            device="cpu",
        )
        assert ctx is not None
        snapshot = SimpleNamespace(
            shifted_labels=labels.clone(),
            old_logprobs=torch.zeros_like(labels, dtype=torch.float32),
            is_weights=None,
            ref_logprobs=None,
            teacher_logprobs=None,
            target_token_ids=None,
        )

        ctx.bind_actor_snapshot(snapshot)

        self.assertEqual(ctx.loss_kwargs.aux_token_fields["age"].tolist(), [[1, 2, 3]])
        self.assertEqual(ctx.loss_kwargs.aux_token_fields["age"].dtype, torch.uint8)

    def test_loss_kwargs_default_dict_not_shared(self):
        labels = torch.tensor([[-100, 2]])
        first = BaseRLLossKwargs(shifted_labels=labels, advantages=torch.zeros_like(labels, dtype=torch.float32))
        second = BaseRLLossKwargs(shifted_labels=labels, advantages=torch.zeros_like(labels, dtype=torch.float32))

        first.aux_token_fields["age"] = torch.tensor([[1, 2]], dtype=torch.uint8)

        self.assertEqual(second.aux_token_fields, {})

    def test_sp_split_preserves_integer_and_bool_dtypes(self):
        labels = torch.tensor([[-100, 2, 3, 4, 5]])
        advantages = torch.zeros_like(labels, dtype=torch.float32)
        kwargs = BaseRLLossKwargs(
            shifted_labels=labels,
            advantages=advantages,
            aux_token_fields={
                "age": torch.tensor([[0, 1, 2, 3, 4]], dtype=torch.uint8),
                "flag": torch.tensor([[True, False, True, False, True]], dtype=torch.bool),
                "idx": torch.tensor([[10, 11, 12, 13, 14]], dtype=torch.int64),
            },
        )
        mesh = _FakeMesh(size=2)

        shards = []
        for rank in (0, 1):
            local = kwargs.model_copy(deep=True)
            with patch("xtuner.v1.data_proto.utils.dist.get_rank", return_value=rank):
                local = local.sp_split(mesh)  # type: ignore[arg-type]
            shards.append(local.aux_token_fields)

        self.assertEqual(shards[0]["age"].dtype, torch.uint8)
        self.assertEqual(shards[1]["age"].dtype, torch.uint8)
        self.assertEqual(shards[0]["age"].tolist(), [[0, 1, 2]])
        self.assertEqual(shards[1]["age"].tolist(), [[3, 4, 0]])
        self.assertEqual(shards[0]["flag"].dtype, torch.bool)
        self.assertEqual(shards[0]["flag"].tolist(), [[True, False, True]])
        self.assertEqual(shards[1]["flag"].tolist(), [[False, True, False]])
        self.assertEqual(shards[0]["idx"].dtype, torch.int64)
        self.assertEqual(shards[1]["idx"].tolist(), [[13, 14, 0]])

    def test_chunk_and_cat_split_and_rejoin_aux_fields(self):
        labels = torch.tensor([[-100, 2, 3, 4, 5]])
        kwargs = BaseRLLossKwargs(
            shifted_labels=labels,
            advantages=torch.zeros_like(labels, dtype=torch.float32),
            aux_token_fields={
                "age": torch.tensor([[0, 1, 2, 3, 4]], dtype=torch.uint8),
                "flag": torch.tensor([[True, False, True, False, True]], dtype=torch.bool),
            },
        )

        chunks = kwargs.chunk(2)

        self.assertEqual([chunk.aux_token_fields["age"].tolist() for chunk in chunks], [[[0, 1]], [[2, 3]], [[4]]])
        self.assertEqual(chunks[0].aux_token_fields["flag"].dtype, torch.bool)
        merged = BaseRLLossKwargs.cat(chunks)
        self.assertEqual(merged.aux_token_fields["age"].tolist(), [[0, 1, 2, 3, 4]])
        self.assertEqual(merged.aux_token_fields["flag"].dtype, torch.bool)

    def test_rollout_is_hooks_receive_aux_fields(self):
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

        self.assertEqual(calls, [aux])

    def test_to_moves_aux_fields_preserving_dtype(self):
        labels = torch.tensor([[-100, 2]])
        kwargs = BaseRLLossKwargs(
            shifted_labels=labels,
            advantages=torch.zeros_like(labels, dtype=torch.float32),
            aux_token_fields={"age": torch.tensor([[1, 2]], dtype=torch.uint8)},
        )

        moved = kwargs.to(torch.device("cpu"))

        self.assertEqual(moved.aux_token_fields["age"].dtype, torch.uint8)
        self.assertEqual(moved.aux_token_fields["age"].device.type, "cpu")
        self.assertEqual(moved.aux_token_fields["age"].tolist(), [[1, 2]])


class TestControllerAuxFields(unittest.TestCase):
    def _controller(self) -> TrainingController:
        controller = TrainingController.__new__(TrainingController)
        controller.advantage_estimator = MagicMock()
        controller.task_adv_weight = 1.0
        controller.distillation = DistillationTrainerAdapter(None)
        controller.logger = MagicMock()
        controller._has_critic = False
        controller.workers = []
        return controller

    def test_prepare_derives_aux_field_dtypes(self):
        states = [
            _publish_state(
                uid=1,
                aux_token_fields={"age": np.zeros(5, dtype=np.uint8), "flag": np.zeros(5, dtype=np.bool_)},
            ),
            _publish_state(
                uid=2,
                aux_token_fields={"age": np.zeros(5, dtype=np.uint8), "flag": np.zeros(5, dtype=np.bool_)},
            ),
        ]

        prepared = self._controller()._prepare_rollout_items([states], rollout_idx=0)

        self.assertEqual(prepared["batch_attr"]["aux_token_field_dtypes"], {"age": "uint8", "flag": "bool"})

    def test_prepare_without_aux_sets_empty_dtypes(self):
        prepared = self._controller()._prepare_rollout_items([[_publish_state()]], rollout_idx=0)
        self.assertEqual(prepared["batch_attr"]["aux_token_field_dtypes"], {})

    def test_prepare_rejects_mismatched_keys(self):
        first = _publish_state(uid=1, aux_token_fields={"age": np.zeros(5, dtype=np.uint8)})
        second = _publish_state(uid=2, aux_token_fields={"other": np.zeros(5, dtype=np.uint8)})
        with self.assertRaisesRegex(ValueError, "aux_token_fields.*rollout_id=2"):
            self._controller()._prepare_rollout_items([[first, second]], rollout_idx=0)

    def test_prepare_rejects_missing_aux_on_one_sample(self):
        first = _publish_state(uid=1, aux_token_fields={"age": np.zeros(5, dtype=np.uint8)})
        second = _publish_state(uid=2)
        with self.assertRaisesRegex(ValueError, "aux_token_fields.*rollout_id=2"):
            self._controller()._prepare_rollout_items([[first, second]], rollout_idx=0)

    def test_prepare_rejects_mismatched_dtypes(self):
        first = _publish_state(uid=1, aux_token_fields={"age": np.zeros(5, dtype=np.uint8)})
        second = _publish_state(uid=2, aux_token_fields={"age": np.zeros(5, dtype=np.int16)})
        with self.assertRaisesRegex(ValueError, "aux_token_fields.*rollout_id=2"):
            self._controller()._prepare_rollout_items([[first, second]], rollout_idx=0)


if __name__ == "__main__":
    unittest.main()
