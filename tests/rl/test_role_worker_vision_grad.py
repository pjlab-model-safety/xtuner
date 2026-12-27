"""Vision grads of a step without media must not reach the optimizer.

TestNoMediaUpdate
    test_no_media_discards_vision_grads_before_adamw: 全局无图时视觉梯度在 AdamW 前丢弃
    test_media_on_other_rank_updates_vision: 别的 rank 有图时视觉照常更新
    test_vision_only_no_media_skips_optimizer_and_lr: 只训视觉且全局无图时跳过优化器与 LR
    test_frozen_vision_issues_no_collective: 视觉冻结时不发额外集合通信
"""

from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest
import torch
from torch import nn

from xtuner.v1.data_proto.sequence_context import SequenceContext
from xtuner.v1.engine.train_engine import TrainEngine
from xtuner.v1.model.base import ModelItem
from xtuner.v1.optim import AdamW
from xtuner.v1.rl.trainer import role_worker as role_worker_mod
from xtuner.v1.rl.trainer.role_worker import RoleWorker


class _TinyCompose(nn.Module):
    """Compose layout with the same module names as ``BaseComposeModel``."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.vision_tower = nn.Linear(4, 4)
        self.multi_modal_projector = nn.Linear(4, 4)
        self.language_model = nn.Linear(4, 1)

    def trainable_parameters(self) -> list[tuple[str, nn.Parameter]]:
        return [(name, p) for name, p in self.named_parameters() if p.requires_grad]

    def scale_and_reduce_grad(self) -> None:
        pass

    def cal_grad_norm(self, grads: list[torch.Tensor], dtype: torch.dtype = torch.float32) -> Any:
        norm = torch.linalg.vector_norm(torch.stack([g.norm() for g in grads]))
        return norm, {"cpu": grads}

    def step_loss(self, has_media: bool) -> torch.Tensor:
        text = self.language_model(torch.ones(1, 4)).sum()
        # Like Qwen3-VL's dummy vision pass: text-only packs still touch the vision path at zero weight.
        visual = self.multi_modal_projector(self.vision_tower(torch.ones(1, 4))).sum()
        return text + visual * (1.0 if has_media else 0.0)


class _Role(RoleWorker):
    role_name = "actor"

    def fit(self, batch: Any) -> Any:
        raise NotImplementedError


def _role(*, freeze: tuple[str, ...] = ()) -> tuple[_Role, _TinyCompose]:
    model = _TinyCompose()
    for name in freeze:
        getattr(model, name).requires_grad_(False)
    engine = TrainEngine.__new__(TrainEngine)
    engine.model = model  # type: ignore[assignment]
    engine.has_freeze_params = bool(freeze)
    engine.model_cfg = SimpleNamespace(dcp_ignore_frozen_params=True)  # type: ignore[assignment]
    engine.optimizer = AdamW([p for p in model.parameters() if p.requires_grad], lr=0.1, weight_decay=0.5)
    engine.optim_cfg = SimpleNamespace(max_grad_norm=1.0, skip_grad_norm_threshold=None)  # type: ignore[assignment]

    def train_step(data_batches: list[ModelItem]) -> dict:
        for item in data_batches:
            model.step_loss(item["seq_ctx"].pixel_values is not None).backward()
        return {"logs_info": {}, "extra_info": SimpleNamespace(get=lambda: {})}

    engine.train_step = train_step  # type: ignore[method-assign]

    role = _Role.__new__(_Role)
    role.engine = engine
    role.device = torch.device("cpu")
    role.rank = 0
    role.logger = Mock()
    role._global_train_step = 0
    role.lr_scheduler = torch.optim.lr_scheduler.StepLR(engine.optimizer, step_size=1, gamma=0.5)
    return role, model


def _items(has_media: bool) -> list[ModelItem]:
    seq_ctx = SequenceContext.from_input_ids((torch.ones(1, 4, dtype=torch.long),), device="cpu")
    if has_media:
        seq_ctx.pixel_values = torch.ones(4, 8)  # type: ignore[assignment]
    return [{"seq_ctx": seq_ctx, "loss_ctx": None}]


def _snapshot(module: nn.Module) -> list[torch.Tensor]:
    return [p.detach().clone() for p in module.parameters()]


def _changed(module: nn.Module, before: list[torch.Tensor]) -> bool:
    return any(not torch.equal(p, b) for p, b in zip(module.parameters(), before))


@pytest.fixture(autouse=True)
def _cpu_device(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(role_worker_mod, "DEVICE_MODULE", Mock())
    monkeypatch.setattr(role_worker_mod, "get_device_memory_stats", lambda **_: {})


def _fake_dist(monkeypatch: pytest.MonkeyPatch, remote_has_media: bool) -> Mock:
    def all_reduce(tensor: torch.Tensor, op: Any = None) -> None:
        # MAX with one remote rank's flag.
        tensor.fill_(max(tensor.item(), float(remote_has_media)))

    fake = Mock(is_available=Mock(return_value=True), is_initialized=Mock(return_value=True))
    fake.all_reduce = Mock(side_effect=all_reduce)
    fake.ReduceOp = torch.distributed.ReduceOp
    monkeypatch.setattr(role_worker_mod, "dist", fake)
    return fake


def _sharded_resume(rank: int, root: Path) -> None:
    import torch.distributed as dist
    from torch.distributed.tensor import DeviceMesh, DTensor, Shard, distribute_tensor

    dist.init_process_group(
        "gloo", init_method=(root / "rdzv").as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=60)
    )
    try:
        role, _ = _role()
        assert not role._any_rank_has_media(_items(False))
        assert role._any_rank_has_media(_items(False) + _items(rank == 1))
        mesh = DeviceMesh("cpu", [0, 1])

        def build() -> TrainEngine:
            engine = TrainEngine.__new__(TrainEngine)
            model = nn.Module()
            for name in ("language_model", "vision_tower"):
                layer = nn.Linear(4, 4, bias=False)
                weight = torch.arange(16, dtype=torch.float32).reshape(4, 4)
                layer.weight = nn.Parameter(distribute_tensor(weight, mesh, [Shard(0)]))
                model.add_module(name, layer)
            engine.model = model  # type: ignore[assignment]
            engine.model_cfg = SimpleNamespace(dcp_ignore_frozen_params=True)  # type: ignore[assignment]
            engine.has_freeze_params = False
            engine.optimizer = AdamW(model.parameters(), lr=0.1)
            return engine

        original, restored = build(), build()
        language, vision = original.model.parameters()
        language.grad = torch.ones_like(language)
        original.optimizer.step()
        original.optimizer.zero_grad(set_to_none=True)
        with patch("xtuner.v1.engine.train_engine.profile_time_and_memory", lambda _: nullcontext()):
            original.save_dcp(root / "actor")
            assert vision not in original.optimizer.state
            restored.load_dcp(root / "actor")
        for engine in (original, restored):
            for p in engine.model.parameters():
                p.grad = torch.full_like(p, rank + 1.0)
            engine.optimizer.step()
        for p, q in zip(original.model.parameters(), restored.model.parameters(), strict=True):
            assert torch.equal(p.to_local(), q.to_local())
            expected, actual = original.optimizer.state[p], restored.optimizer.state[q]
            assert actual["step"] == expected["step"] == (1 if p is vision else 2)
            for key in ("exp_avg", "exp_avg_sq"):
                assert isinstance(actual[key], DTensor) and actual[key].placements == (Shard(0),)
                assert torch.equal(actual[key].to_local(), expected[key].to_local())
    finally:
        dist.destroy_process_group()


class TestNoMediaUpdate:
    """Optimizer protection for vision modules in RL steps."""

    def test_first_sharded_vision_update_after_resume(self, tmp_path: Path) -> None:
        torch.multiprocessing.spawn(_sharded_resume, args=(tmp_path,), nprocs=2)

    def test_no_media_discards_vision_grads_before_adamw(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 全局无图时视觉梯度在 AdamW 前丢弃：没有动量、没有 weight decay，LM 照常更新。
        role, model = _role()
        _fake_dist(monkeypatch, remote_has_media=False)
        vision, projector, lm = (
            _snapshot(model.vision_tower),
            _snapshot(model.multi_modal_projector),
            _snapshot(model.language_model),
        )
        role._train_update(_items(has_media=False))
        assert not _changed(model.vision_tower, vision)
        assert not _changed(model.multi_modal_projector, projector)
        assert _changed(model.language_model, lm)
        state = role.engine.optimizer.state
        assert all(p not in state for p in model.vision_tower.parameters())
        assert all(p not in state for p in model.multi_modal_projector.parameters())
        assert role.lr_scheduler is not None and role.lr_scheduler.last_epoch == 1

    @pytest.mark.parametrize("vision_only", [False, True])
    def test_text_step_preserves_existing_momentum(self, monkeypatch: pytest.MonkeyPatch, vision_only: bool) -> None:
        role, model = _role(freeze=("language_model",) if vision_only else ())
        _fake_dist(monkeypatch, remote_has_media=False)
        role._train_update(_items(False) + _items(True))
        params = [*model.vision_tower.parameters(), *model.multi_modal_projector.parameters()]
        state = role.engine.optimizer.state
        before = [(p.detach().clone(), {k: v.clone() for k, v in state[p].items()}) for p in params]
        assert all(s["step"] == 1 and s["exp_avg"].abs().sum() > 0 for _, s in before)
        role._train_update(_items(False) + _items(False))
        for param, (value, snapshot) in zip(params, before, strict=True):
            assert torch.equal(param, value)
            assert all(torch.equal(state[param][k], v) for k, v in snapshot.items())
        assert role.lr_scheduler.last_epoch == (1 if vision_only else 2)

    @pytest.mark.parametrize("vision_only", [False, True])
    @pytest.mark.parametrize("prior_image", [False, True])
    def test_resume_after_text_step_matches_continuous_training(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, vision_only: bool, prior_image: bool
    ) -> None:
        import torch.distributed as dist

        from xtuner.v1.train.trainer import LoadCheckpointConfig

        monkeypatch.setattr("xtuner.v1.engine.train_engine.profile_time_and_memory", lambda _: nullcontext())
        monkeypatch.setattr(_Role, "_scheduler_config", lambda self: {"step_size": 1, "gamma": 0.5})
        freeze = ("language_model",) if vision_only else ()
        role, model = _role(freeze=freeze)
        resumed, restored = _role(freeze=freeze)
        path = tmp_path / "actor"
        dist.init_process_group("gloo", init_method=(tmp_path / "rdzv").as_uri(), world_size=1, rank=0)
        try:
            if prior_image:
                role._train_update(_items(True))
            role._train_update(_items(False))
            initialized = set(role.engine.optimizer.state)
            staged = role.engine._get_dcp_state_dict(cpu_offload=False)
            assert staged["optimizer"]["state"]["vision_tower.weight"]["step"] == int(prior_image)
            role.save(path)
            assert set(role.engine.optimizer.state) == initialized
            resumed.resume(path, LoadCheckpointConfig(checkpoint_path=path))
            state = resumed.engine.optimizer.state[restored.vision_tower.weight]
            assert state["step"] == int(prior_image)
            if not prior_image:
                assert state["exp_avg"].count_nonzero() == state["exp_avg_sq"].count_nonzero() == 0
            for worker in (role, resumed):
                worker._train_update(_items(True))
            assert role.lr_scheduler.state_dict() == resumed.lr_scheduler.state_dict()
            assert role._global_train_step == resumed._global_train_step == 2 + int(prior_image)
            for p, q in zip(model.parameters(), restored.parameters(), strict=True):
                assert torch.equal(p, q)
                if p.requires_grad:
                    for key, value in role.engine.optimizer.state[p].items():
                        assert torch.equal(value, resumed.engine.optimizer.state[q][key])
            assert state["step"] == 1 + int(prior_image)
        finally:
            dist.destroy_process_group()

    def test_media_on_other_rank_updates_vision(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 本 rank 无图但别的 rank 有图：视觉梯度保留，视觉参数照常更新。
        role, model = _role()
        fake = _fake_dist(monkeypatch, remote_has_media=True)
        vision = _snapshot(model.vision_tower)
        role._train_update(_items(has_media=False))
        fake.all_reduce.assert_called_once()
        assert _changed(model.vision_tower, vision)

    def test_vision_only_no_media_skips_optimizer_and_lr(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 只训视觉且全局无图：整次更新跳过，参数、优化器状态和 LR 都不动，梯度清空。
        role, model = _role(freeze=("language_model",))
        _fake_dist(monkeypatch, remote_has_media=False)
        before = _snapshot(model)
        log = role._train_update(_items(has_media=False))
        assert not _changed(model, before)
        assert not role.engine.optimizer.state
        assert all(p.grad is None for p in model.parameters())
        assert role.lr_scheduler is not None and role.lr_scheduler.last_epoch == 0
        assert log["grad_norm"] == 0.0

    def test_frozen_vision_issues_no_collective(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 视觉和投影层都冻结：不发额外 all_reduce，LM 照常更新。
        role, model = _role(freeze=("vision_tower", "multi_modal_projector"))
        fake = _fake_dist(monkeypatch, remote_has_media=False)
        lm = _snapshot(model.language_model)
        role._train_update(_items(has_media=False))
        fake.all_reduce.assert_not_called()
        assert _changed(model.language_model, lm)
