"""Qwen3-VL/Qwen3.5 vision-feature fusion tests.

The compose model, its fusion code and the language model are real XTuner code. Only the vision tower and the
projector are replaced by small CPU modules, because the real vision tower allocates CUDA streams at construction.
The small tower keeps the real tower's SP contract: pad pixels to ``sp_size * 4`` rows, keep this rank's slice and
merge every 4 patches into one feature.

TestQwen3_5FusionPath
    test_qwen3_5_configs_build_qwen3_vl_compose_model
TestVisionFeatureFusion
    test_fused_features_replace_placeholders_and_receive_gradients
    test_mismatched_feature_count_raises
    test_text_only_runs_dummy_vision_for_zero_gradients
    test_only_llm_forward_skips_vision
TestSequenceParallelFusion
    test_sp_gathers_gradients_for_rank_without_image_tokens
"""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch import nn
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh

from xtuner.v1.data_proto.utils import split_for_sequence_parallel
from xtuner.v1.model.compose.qwen3_5 import (
    Qwen3_5_VLDense4BConfig,
    Qwen3_5_VLMoE35BA3Config,
    Qwen3_5_VLMoE35BA3SplitConfig,
)
from xtuner.v1.model.compose.qwen3_5.qwen3_5_config import (
    Qwen3_5_BaseConfig,
    Qwen3_5_ProjectorConfig,
    Qwen3_5_VisionConfig,
)
from xtuner.v1.model.compose.qwen3_vl import Qwen3VLForConditionalGeneration
from xtuner.v1.model.compose.qwen3_vl.qwen3_vl_config import Qwen3VLBaseConfig
from xtuner.v1.model.dense.qwen3_5_text import Qwen3_5_VLTextDenseConfig
from xtuner.v1.model.moe.moe import SequenceContext
from xtuner.v1.module.attention import MHAConfig
from xtuner.v1.module.mtp import MTPConfig


# The dummy text-only path feeds 1536-dim pixels, so the small tower must accept that width.
PIXEL_DIM = 1536
VISION_DIM = 8
TEXT_DIM = 16
VOCAB_SIZE = 32
IMAGE_TOKEN_ID = 29
VIDEO_TOKEN_ID = 28


class _TinyVisionTower(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.patch = nn.Linear(PIXEL_DIM, VISION_DIM)

    def forward(
        self,
        pixel_values: torch.Tensor,
        grid_thw: torch.Tensor,
        sequence_parallel_mesh: DeviceMesh | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        if sequence_parallel_mesh is not None and sequence_parallel_mesh.size() > 1:
            div_num = sequence_parallel_mesh.size() * 4
            pixel_values = F.pad(pixel_values, (0, 0, 0, (-pixel_values.shape[0]) % div_num))
            pixel_values = split_for_sequence_parallel(pixel_values, dim=0, sp_mesh=sequence_parallel_mesh)
        # Qwen3.5 has no deepstack layers.
        return self.patch(pixel_values), []


class _TinyProjector(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.merge = nn.Linear(4 * VISION_DIM, TEXT_DIM)

    def forward(
        self, hidden_states: torch.Tensor, deepstack: list[torch.Tensor]
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        return self.merge(hidden_states.reshape(-1, 4 * VISION_DIM)), deepstack


class _TinyVisionConfig(Qwen3_5_VisionConfig):
    def build(self):
        return _TinyVisionTower()


class _TinyProjectorConfig(Qwen3_5_ProjectorConfig):
    def build(self):
        return _TinyProjector()


def _build_model(
    only_llm_forward: bool = False,
    *,
    freeze_language: bool = False,
    freeze_projector: bool = False,
    critic: bool = False,
    mtp: MTPConfig | None = None,
) -> Qwen3VLForConditionalGeneration:
    from xtuner.v1.model.base import HeadConfig

    torch.manual_seed(0)
    config = Qwen3_5_BaseConfig(
        freeze_language=freeze_language,
        freeze_projector=freeze_projector,
        vision_config=_TinyVisionConfig(attn_impl="eager_attention"),
        projector_config=_TinyProjectorConfig(vision_hidden_size=VISION_DIM, text_hidden_size=TEXT_DIM),
        text_config=Qwen3_5_VLTextDenseConfig(
            vocab_size=VOCAB_SIZE,
            max_position_embeddings=128,
            eos_token_id=VOCAB_SIZE - 1,
            hidden_size=TEXT_DIM,
            intermediate_size=64,
            rms_norm_eps=1e-6,
            hidden_act="silu",
            attention=MHAConfig(num_attention_heads=4, num_key_value_heads=4, head_dim=4, attn_impl="eager_attention"),
            num_hidden_layers=0 if mtp is None else 1,
            mtp_config=mtp,
            head_config=HeadConfig(type="value_head" if critic else "lm_head"),
        ),
        image_token_id=IMAGE_TOKEN_ID,
        video_token_id=VIDEO_TOKEN_ID,
        only_llm_forward=only_llm_forward,
        compile_cfg=False,
    )
    model = config.build()
    assert isinstance(model, Qwen3VLForConditionalGeneration)
    return model


def _seq_ctx(
    input_ids: list[int],
    num_pixels: int | None,
    sp_mesh: DeviceMesh | None = None,
) -> SequenceContext:
    seq_ctx = SequenceContext.from_input_ids((torch.tensor([input_ids]),), device="cpu")
    if num_pixels is not None:
        generator = torch.Generator().manual_seed(1)
        seq_ctx.pixel_values = torch.randn(num_pixels, PIXEL_DIM, generator=generator)  # type: ignore[assignment]
        seq_ctx.image_grid_thw = torch.tensor([[1, 2, num_pixels // 2]])
    if sp_mesh is not None:
        seq_ctx = seq_ctx.split(sp_mesh)
    return seq_ctx


def _reference_logits(model: Qwen3VLForConditionalGeneration, seq_ctx: SequenceContext) -> torch.Tensor:
    # 参考实现：按占位符顺序把投影后的视觉特征直接写入文本嵌入，再走同一个语言模型。
    assert seq_ctx.input_ids is not None and seq_ctx.pixel_values is not None
    features, _ = model.multi_modal_projector(*model.vision_tower(seq_ctx.pixel_values, seq_ctx.image_grid_thw))
    embeds = model.language_model.embed_tokens(seq_ctx.input_ids).clone()
    mask = (seq_ctx.input_ids == IMAGE_TOKEN_ID) | (seq_ctx.input_ids == VIDEO_TOKEN_ID)
    embeds[mask] = features
    return model.language_model(seq_ctx.copy(input_ids=None, inputs_embeds=embeds), None)["logits"]


def _vision_grads(model: Qwen3VLForConditionalGeneration) -> dict[str, torch.Tensor]:
    params = [*model.vision_tower.named_parameters(), *model.multi_modal_projector.named_parameters()]
    return {name: param.grad.detach().clone() for name, param in params if param.grad is not None}


def _loss_weights(length: int) -> torch.Tensor:
    return torch.linspace(-1.0, 1.0, length * VOCAB_SIZE).reshape(1, length, VOCAB_SIZE)


# Image tokens: one image, 2 merged features (8 patches).
IMAGE_IDS = [1, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 3, 4, 5, 6, 7]


class TestQwen3_5FusionPath:
    """Qwen3.5 compose configs route through the Qwen3-VL fusion code."""

    def test_qwen3_5_configs_build_qwen3_vl_compose_model(self):
        # 验证 Qwen3.5 各 compose 配置都沿用 Qwen3-VL 的 build，因而走同一份融合路径。
        for config_cls in (Qwen3_5_VLDense4BConfig, Qwen3_5_VLMoE35BA3Config, Qwen3_5_VLMoE35BA3SplitConfig):
            assert issubclass(config_cls, Qwen3VLBaseConfig)
            assert config_cls.build is Qwen3VLBaseConfig.build
        assert isinstance(_build_model(), Qwen3VLForConditionalGeneration)


class TestVisionFeatureFusion:
    """Single-rank fusion through the public compose forward."""

    @pytest.mark.parametrize("critic", [True, False])
    def test_frozen_backbone_preserves_visual_gradient_and_critic_head(self, critic: bool) -> None:
        model = _build_model(freeze_language=True, freeze_projector=True, critic=critic)
        logits = model(_seq_ctx(IMAGE_IDS, num_pixels=8), None)["logits"]
        logits.square().sum().backward()
        assert all(not p.requires_grad for p in model.multi_modal_projector.parameters())
        assert not model.language_model.embed_tokens.weight.requires_grad
        assert model.language_model.lm_head.weight.requires_grad == critic
        assert (model.language_model.lm_head.weight.grad is not None) == critic
        assert model.vision_tower.patch.weight.grad.abs().sum() > 0

    @pytest.mark.parametrize("after_image", [False, True])
    def test_frozen_language_policy_gradient_is_causal(
        self, monkeypatch: pytest.MonkeyPatch, after_image: bool
    ) -> None:
        from xtuner.v1.rl.loss import GRPOLossConfig
        from xtuner.v1.rl.utils import gather_logprobs

        monkeypatch.setattr(Qwen3_5_VLTextDenseConfig, "layers_type", property(lambda self: ["full_attention"]))
        mtp = MTPConfig(num_layers=4, share_weights=True, frozen=True)
        model = _build_model(freeze_language=True, mtp=mtp)
        lm = model.language_model
        lm.mtp_block.register_forward_pre_hook(lambda *_: pytest.fail("Frozen MTP must not run"))
        ctx = _seq_ctx([1, 2, 11, 12, 3, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 4, 13], num_pixels=8)
        labels = torch.full_like(ctx.input_ids, -100)
        if after_image:
            labels[0, 7:] = torch.tensor([13, 14])
        else:
            labels[0, 1:3] = torch.tensor([11, 12])
        with torch.no_grad():
            old = gather_logprobs(model(ctx, None)["logits"], labels)
        cfg = GRPOLossConfig(
            mode="chunk",
            chunk_size=3,
            use_kl_loss=False,
            policy_loss_cfg={"loss_type": "vanilla", "cliprange_low": 0.2, "cliprange_high": 0.2},
        )
        data = {"shifted_labels": labels, "advantages": torch.ones_like(old), "old_logprobs": old}
        (policy,) = cfg.loss_ctx_cls.build_batches([cfg.build(data, device="cpu")])
        output = model(ctx, {"lm": policy})
        assert output["mtp_loss"] is None
        output["loss"].backward()
        assert all(not p.requires_grad and p.grad is None for p in lm.parameters())
        grads = _vision_grads(model)
        assert len(grads) == 4
        for grad in grads.values():
            assert torch.isfinite(grad).all()
            assert bool(grad.count_nonzero()) == after_image

    @pytest.mark.parametrize("chunked", [False, True])
    def test_mtp_uses_fused_inputs_without_changing_vision_gradients(
        self, monkeypatch: pytest.MonkeyPatch, chunked: bool
    ) -> None:
        from xtuner.v1.loss import CELossConfig

        # Use a single causal attention layer instead of the CUDA-only linear attention stack.
        monkeypatch.setattr(Qwen3_5_VLTextDenseConfig, "layers_type", property(lambda self: ["full_attention"]))
        monkeypatch.setattr("xtuner.v1.model.dense.dense.DEVICE", "cpu")
        monkeypatch.setattr("xtuner.v1.loss.ce_loss.DEVICE", "cpu")
        monkeypatch.setattr("xtuner.v1.loss.mtp_loss.DEVICE", "cpu")
        mtp = MTPConfig(num_layers=4, share_weights=True, detach_mtp_inputs=True, detach_mtp_lm_head_weight=True)
        model = _build_model(mtp=mtp)
        lm = model.language_model
        if chunked:
            lm.config.lm_loss_cfg = CELossConfig(mode="chunk", chunk_size=3)
        image = _seq_ctx([1, 2, 11, 12, 3, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 4, 13], num_pixels=8)
        text = _seq_ctx([1, 2, 8, 9, 10], num_pixels=None)
        ctx = SequenceContext.cat([image, text])
        labels = torch.tensor([[-100, 11, 12, -100, -100, -100, -100, 13, 14, -100, 8, 9, 10, 11]])
        data = {"seq_ctx": ctx, "shifted_labels": labels, "logprobs": labels.ne(-100).float() * -0.5}
        (loss_ctx,) = lm.build_loss_ctx_batch([data])
        with torch.no_grad():
            fused = lm.embed_tokens(ctx.input_ids)
            features, _ = model.multi_modal_projector(*model.vision_tower(image.pixel_values, image.image_grid_thw))
            fused[0, 5:7] = features
        futures: list[torch.Tensor] = []
        lm.mtp_block.layers[0].register_forward_pre_hook(
            lambda _layer, _args, kwargs: futures.append(kwargs["future_embeddings"]), with_kwargs=True
        )
        output = model(ctx, loss_ctx)
        assert len(futures) == 4
        for depth, future in enumerate(futures, 1):
            expected = torch.zeros_like(fused)
            for start, end in ((0, 9), (9, 14)):
                expected[:, start : end - depth] = fused[:, start + depth : end]
            assert not future.requires_grad and torch.equal(future, expected)
        output["loss"].backward(retain_graph=True)
        main_grads = _vision_grads(model)
        assert len(main_grads) == 4 and all(g.abs().sum() > 0 for g in main_grads.values())
        head_grad = lm.lm_head.weight.grad.clone()
        assert torch.isfinite(output["mtp_loss"])
        output["mtp_loss"].backward()
        assert torch.equal(lm.lm_head.weight.grad, head_grad)
        assert lm.mtp_block.layers[0].eh_proj.weight.grad.abs().sum() > 0
        for name, grad in _vision_grads(model).items():
            assert torch.equal(grad, main_grads[name])

    def test_fused_features_replace_placeholders_and_receive_gradients(self):
        # 验证视觉特征按顺序替换占位符嵌入，且损失梯度回到视觉塔和投影层。
        model = _build_model()
        weights = _loss_weights(len(IMAGE_IDS))

        logits = model(_seq_ctx(IMAGE_IDS, num_pixels=8), None)["logits"]
        (logits * weights).sum().backward()
        grads = _vision_grads(model)
        model.zero_grad(set_to_none=True)

        reference = _reference_logits(model, _seq_ctx(IMAGE_IDS, num_pixels=8))
        (reference * weights).sum().backward()
        reference_grads = _vision_grads(model)

        torch.testing.assert_close(logits, reference, rtol=0, atol=0)
        assert grads.keys() == reference_grads.keys() and len(grads) == 4
        for name, grad in grads.items():
            assert grad.abs().sum() > 0, name
            torch.testing.assert_close(grad, reference_grads[name])

    @pytest.mark.parametrize(
        "input_ids, num_pixels",
        [
            # 3 个占位符、2 份特征。
            pytest.param([1, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 4, 5, 6, 7], 8, id="fewer-features"),
            # 2 个占位符、1 份特征：单行特征可以广播，旧实现也不能放过。
            pytest.param(IMAGE_IDS, 4, id="broadcastable-single-feature"),
        ],
    )
    def test_mismatched_feature_count_raises(self, input_ids, num_pixels):
        # 复现：旧实现吞掉计数不符的异常，丢弃图像继续训练；现在必须直接报错。
        model = _build_model()
        with pytest.raises(ValueError, match="do not match"):
            model(_seq_ctx(input_ids, num_pixels=num_pixels), None)

    def test_text_only_runs_dummy_vision_for_zero_gradients(self):
        # 验证纯文本样本仍跑一次假图像，使视觉参数得到全零梯度而不是没有梯度，文本输出不变。
        model = _build_model()
        input_ids = [1, 2, 3, 4]
        seq_ctx = _seq_ctx(input_ids, num_pixels=None)

        logits = model(seq_ctx, None)["logits"]
        logits.sum().backward()

        expected = model.language_model(_seq_ctx(input_ids, num_pixels=None), None)["logits"]
        torch.testing.assert_close(logits, expected, rtol=0, atol=0)
        grads = _vision_grads(model)
        assert len(grads) == 4
        assert all(torch.count_nonzero(grad) == 0 for grad in grads.values())

    def test_only_llm_forward_skips_vision(self):
        # 验证 only_llm_forward 下纯文本不调用视觉塔，带图像输入则拒绝。
        model = _build_model(only_llm_forward=True)
        calls: list[int] = []
        model.vision_tower.register_forward_hook(lambda *_: calls.append(1))
        input_ids = [1, 2, 3, 4]

        logits = model(_seq_ctx(input_ids, num_pixels=None), None)["logits"]

        expected = model.language_model(_seq_ctx(input_ids, num_pixels=None), None)["logits"]
        torch.testing.assert_close(logits, expected, rtol=0, atol=0)
        assert calls == []
        with pytest.raises(AssertionError, match="only_llm_forward"):
            model(_seq_ctx(IMAGE_IDS, num_pixels=8), None)


def _sp_worker(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2, timeout=timedelta(seconds=60)
    )
    try:
        mesh = init_device_mesh("cpu", (2,))
        model = _build_model()
        weights = _loss_weights(len(IMAGE_IDS))

        reference = _reference_logits(model, _seq_ctx(IMAGE_IDS, num_pixels=8))
        (reference * weights).sum().backward()
        reference_grads = _vision_grads(model)
        model.zero_grad(set_to_none=True)

        # 两个图像占位符都在 rank 0 的半段；rank 1 本地没有占位符，但它算出的第二份特征被 rank 0 使用。
        sp_ctx = _seq_ctx(IMAGE_IDS, num_pixels=8, sp_mesh=mesh)
        local = slice(rank * 4, rank * 4 + 4)
        assert (sp_ctx.input_ids == IMAGE_TOKEN_ID).sum() == (2 if rank == 0 else 0)
        logits = model(sp_ctx, None)["logits"]
        torch.testing.assert_close(logits, reference[:, local])
        (logits * weights[:, local]).sum().backward()

        grads = _vision_grads(model)
        assert grads.keys() == reference_grads.keys() and len(grads) == 4
        for name, grad in grads.items():
            dist.all_reduce(grad)
            torch.testing.assert_close(grad, reference_grads[name])

        # 计数不符时两个 rank 都在全收集后得出同一结论并报错，不会一边报错一边卡在通信里。
        mismatch_ids = [1, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 4, 5, 6, 7]
        with pytest.raises(ValueError, match="do not match"):
            model(_seq_ctx(mismatch_ids, num_pixels=8, sp_mesh=mesh), None)
        with pytest.raises(ValueError, match="do not match"):
            model(_seq_ctx(IMAGE_IDS, num_pixels=4, sp_mesh=mesh), None)
        dist.barrier()
    finally:
        dist.destroy_process_group()


class TestSequenceParallelFusion:
    """Two-rank gloo SP fusion through the public compose forward."""

    def test_sp_gathers_gradients_for_rank_without_image_tokens(self, tmp_path):
        # 验证 SP 下特征全收集后按占位符切分，梯度经全收集回到产出特征的 rank，无占位符的 rank 也参与反传。
        mp.spawn(_sp_worker, args=(str(tmp_path / "sp-fusion"),), nprocs=2, join=True)
