"""RLDataPacker.plan 视觉 patch 预算的公开行为测试。

- TestPatchBudgetPlan
    - test_no_budget_matches_strategy_plan: 不传预算时与原策略计划一致
    - test_split_keeps_rank_step_and_budget: 拆包后每包不超 patch 与 token 预算，样本留在原 rank/step
    - test_split_reuses_empty_slots: 拆出的子包优先占用对齐用的空包，不额外增加 padding
    - test_split_aligns_pack_count_across_ranks: 拆包后同一 step 各 DP rank 包数一致
    - test_restore_rows_after_split: 拆包后 restore_rows 仍按全局顺序还原
    - test_longest_first_orders_packs_after_split: 拆包后 longest_first 仍按拆出的长度排序
    - test_invalid_budget_rejected: 预算参数不成对、长度不符或单样本超预算时报错
"""

import pytest
import torch

from xtuner.v1.rl.trainer.pack import PackPlan, RLDataPacker, TokenBatchProto


STRATEGIES = ["legacy", "greedy", "balance", "native", "lpt"]


def _make_packer(strategy: str, world_size: int = 2, optimizer_steps: int = 2) -> RLDataPacker:
    return RLDataPacker(
        pack_max_length=32,
        world_size=world_size,
        data_replicate_size=1,
        optimizer_steps=optimizer_steps,
        pack_strategy=strategy,  # type: ignore[arg-type]
        pack_seed=0,
    )


def _global_steps(plan: PackPlan) -> list[list[list[list[int]]]]:
    return [[[[rank.global_indices[i] for i in pack] for pack in step] for step in rank.steps] for rank in plan.ranks]


@pytest.fixture(autouse=True)
def _deterministic(monkeypatch):
    monkeypatch.setattr("xtuner.v1.rl.trainer.pack.XTUNER_DETERMINISTIC", True)


class TestPatchBudgetPlan:
    """视觉 patch 预算拆包：保留原策略的 DP/step 分配、对齐与还原语义。"""

    @pytest.mark.parametrize("strategy", STRATEGIES)
    def test_no_budget_matches_strategy_plan(self, strategy):
        # 无预算时 plan 输出与不带参数调用完全相同
        lengths = [5, 9, 3, 12, 7, 4, 8, 6]
        left = _make_packer(strategy).plan(lengths)
        right = _make_packer(strategy).plan(lengths, patch_counts=None, max_patches=None)
        assert left.ranks == right.ranks
        assert left.metrics["packing/padding_tokens"] == right.metrics["packing/padding_tokens"]

    @pytest.mark.parametrize("strategy", STRATEGIES)
    def test_split_keeps_rank_step_and_budget(self, strategy):
        # 每包 patch 与 token 都在预算内；每个样本留在原 rank 与原 step
        lengths = [5, 9, 3, 12, 7, 4, 8, 6, 2, 10]
        patches = [6, 0, 5, 7, 3, 6, 0, 4, 8, 2]
        base = _global_steps(_make_packer(strategy).plan(lengths))
        plan = _make_packer(strategy).plan(lengths, patch_counts=patches, max_patches=8)
        steps = _global_steps(plan)

        def location(nested):
            return {i: (r, s) for r, rank in enumerate(nested) for s, step in enumerate(rank) for p in step for i in p}

        assert location(steps) == location(base)
        for rank in steps:
            for step in rank:
                for pack in step:
                    assert sum(patches[i] for i in pack) <= 8
                    assert sum(lengths[i] for i in pack) <= 32
        real = sum(lengths)
        num_packs = sum(len(step) for rank in steps for step in rank)
        assert plan.metrics["packing/real_tokens"] == real
        assert plan.metrics["packing/padding_tokens"] == num_packs * 32 - real
        assert plan.metrics["packing/num_packs"] == num_packs

    def test_split_reuses_empty_slots(self):
        # legacy 两个 rank、一个 step：rank1 的 [2, 3] 拆成两包，占掉原本对齐用的空包，不新增 pack
        packer = _make_packer("legacy", world_size=2, optimizer_steps=1)
        lengths = [16, 16, 16, 16, 16, 16]
        base = packer.plan(lengths)
        assert base.metrics["packing/num_packs"] == 4  # 三个实包 + 一个空包
        patches = [0, 0, 4, 4, 0, 0]
        plan = packer.plan(lengths, patch_counts=patches, max_patches=4)
        assert plan.metrics["packing/num_packs"] == 4
        assert plan.metrics["packing/padding_tokens"] == base.metrics["packing/padding_tokens"]

    @pytest.mark.parametrize("strategy", STRATEGIES)
    def test_split_aligns_pack_count_across_ranks(self, strategy):
        # 拆包后同一 step 各 rank 的 pack 数相同，step 数不变
        lengths = [4] * 12
        patches = [3] * 12
        base = _make_packer(strategy).plan(lengths)
        plan = _make_packer(strategy).plan(lengths, patch_counts=patches, max_patches=3)
        steps = _global_steps(plan)
        assert {len(rank) for rank in steps} == {len(base.ranks[0].steps)}
        for step_idx in range(len(steps[0])):
            assert len({len(rank[step_idx]) for rank in steps}) == 1
        assert all(len(pack) <= 1 for rank in steps for step in rank for pack in step)

    def test_restore_rows_after_split(self):
        # 按 RankPlan 本地顺序回传的行经 restore_rows 回到全局顺序
        lengths = [5, 9, 3, 12, 7, 4]
        patches = [6, 6, 6, 6, 6, 6]
        plan = _make_packer("legacy").plan(lengths, patch_counts=patches, max_patches=6)
        payloads = [
            TokenBatchProto.concat([torch.full((lengths[g],), float(g)) for g in rank.global_indices])
            for rank in plan.ranks
        ]
        rows = plan.restore_rows(payloads)
        assert [int(row[0]) for row in rows] == list(range(len(lengths)))
        assert [row.numel() for row in rows] == lengths

    @pytest.mark.parametrize("pack_align", [None, 8])
    def test_longest_first_orders_packs_after_split(self, pack_align):
        # 带图的 [0, 1] 拆成 [0]、[1] 后不再占最长槽位：[1] 排到 [2, 3] 之后，还原不受影响
        packer = RLDataPacker(
            pack_max_length=32,
            world_size=1,
            data_replicate_size=1,
            optimizer_steps=1,
            pack_strategy="legacy",
            pack_align=pack_align,
            pack_order="longest_first",
        )
        lengths = [20, 8, 12, 12]
        patches = [6, 6, 0, 0]
        plan = packer.plan(lengths, patch_counts=patches, max_patches=8)
        assert _global_steps(plan) == [[[[0], [2, 3], [1]]]]
        payloads = [
            TokenBatchProto.concat([torch.full((lengths[g],), float(g)) for g in rank.global_indices])
            for rank in plan.ranks
        ]
        rows = plan.restore_rows(payloads)
        assert [int(row[0]) for row in rows] == list(range(len(lengths)))

    def test_invalid_budget_rejected(self):
        # 参数不成对、长度不符、预算非正或单样本超预算都报错
        packer = _make_packer("legacy")
        with pytest.raises(ValueError):
            packer.plan([4, 4], patch_counts=[1, 1])
        with pytest.raises(ValueError):
            packer.plan([4, 4], max_patches=2)
        with pytest.raises(ValueError):
            packer.plan([4, 4], patch_counts=[1], max_patches=2)
        with pytest.raises(ValueError):
            packer.plan([4, 4], patch_counts=[1, 1], max_patches=0)
        with pytest.raises(ValueError):
            packer.plan([4, 4], patch_counts=[1, 3], max_patches=2)
