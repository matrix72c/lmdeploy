# Copyright (c) OpenMMLab. All rights reserved.
import sys
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3_5Config

from lmdeploy.pytorch.config import override_hf_config
from lmdeploy.pytorch.model_inputs import StepContextManager
from lmdeploy.pytorch.models.qwen2_5_vl import Qwen2_5_VLVisionAttention
from lmdeploy.pytorch.models.qwen3_5 import Qwen3_5ForConditionalGeneration
from lmdeploy.vl.constants import Modality


@pytest.mark.parametrize('use_fa3', [False, True])
@torch.inference_mode()
def test_vision_attention_and_fusion(monkeypatch, use_fa3):
    from lmdeploy.pytorch.kernels.cuda.apply_rotary_pos_emb import apply_rotary_pos_emb_qk_kernel

    config = Qwen3_5Config(
        vision_config=dict(depth=2, hidden_size=144, num_heads=2, out_hidden_size=64, intermediate_size=192,
                           num_position_embeddings=16, patch_size=2, temporal_patch_size=2),
        text_config=dict(hidden_size=64, vocab_size=32, num_hidden_layers=1, intermediate_size=128,
                         layer_types=['full_attention'], num_attention_heads=1, num_key_value_heads=1, head_dim=64))
    if use_fa3:
        override_hf_config(config, {'vision_config': {'use_fa3': True}})
    model = Qwen3_5ForConditionalGeneration(config, StepContextManager(), dtype=torch.bfloat16, device='cpu')
    for param in model.parameters():
        param.normal_(std=0.02)
    images = [
        SimpleNamespace(modality=Modality.IMAGE, meta=dict(grid_thw=torch.tensor([t, h, w]), image_token_id=3),
                        data=torch.randn(t * h * w, 24)) for t, h, w in [(1, 2, 2), (2, 4, 2)]
    ]
    ids = torch.tensor([[1, 3, 2, 3, 3, 3, 3, 2]])
    context = SimpleNamespace(input_ids=ids, position_ids=torch.arange(8)[None], attn_metadata=None,
                              named_state_caches=None, state_caches=[torch.empty(0, 0), torch.empty(0, 0)],
                              input_multimodals=[dict(mm_data=images)], input_embeddings=None,
                              input_embedding_indexing=None, state_offsets=None)
    inputs = model.prepare_inputs_for_generation([None], context=context)
    calls = []

    def native(self, hidden_states, cu_seqlens, rotary_pos_emb):
        assert all(t.dtype == torch.bfloat16 for t in rotary_pos_emb)
        calls.append('native')
        return hidden_states

    def rotate(q, k, cos, sin, q_out, k_out, **kwargs):
        assert kwargs['ENABLE_FP32_COMPUTE'] and kwargs['enable_fp_fusion'] is False
        assert cos.dtype == sin.dtype == torch.float32
        assert q.dtype == k.dtype == torch.bfloat16
        q_out.copy_(q)
        k_out.copy_(k)
        calls.append('rotate')

    def fa3(q, k, v, *, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, causal, softmax_scale, num_splits):
        assert cu_seqlens_q is cu_seqlens_k and cu_seqlens_q.dtype == torch.int32
        assert cu_seqlens_q.tolist() == [0, 4, 12, 20]
        assert max_seqlen_q == max_seqlen_k == 8
        assert not causal and num_splits == 1 and softmax_scale == 72**-0.5
        assert q.shape == k.shape == v.shape == (20, 2, 72)
        calls.append('fa3')
        return v

    monkeypatch.setattr(Qwen2_5_VLVisionAttention, 'forward', native)
    monkeypatch.setattr(apply_rotary_pos_emb_qk_kernel, 'run', rotate)
    monkeypatch.setitem(sys.modules, 'lmdeploy.pytorch.third_party.flash_attn_interface',
                        SimpleNamespace(flash_attn_varlen_func=fa3) if use_fa3 else None)
    monkeypatch.setattr(model.model.language_model, 'forward', lambda **kwargs: kwargs['inputs_embeds'])
    projected = []
    model.model.visual.merger.register_forward_hook(lambda m, args, out: projected.append(out))
    fused = model(**inputs)['hidden_states']
    assert calls == (['rotate', 'fa3'] if use_fa3 else ['native']) * 2
    assert torch.equal(fused[ids == 3], projected[0])
    assert torch.equal(fused[ids != 3], model.get_input_embeddings()(ids)[ids != 3])


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(), reason='requires CUDA BF16')
def test_vision_rotary_rounds_before_add():
    from lmdeploy.pytorch.kernels.cuda import apply_rotary_pos_emb

    # Fused multiply-add rounds the first half to 1.0234375 instead of 1.015625.
    q = torch.ones((8, 2, 72), dtype=torch.bfloat16, device='cuda')
    q[..., :36] = 1.234375
    cos = torch.full((8, 72), 0.9476791024208069, device='cuda')
    sin = torch.full_like(cos, 0.15026003122329712)
    rotated = apply_rotary_pos_emb(q, q, cos, sin, enable_fp32_compute=True, enable_fp_fusion=False)
    half = torch.cat((-q[..., 36:], q[..., :36]), dim=-1)
    expected = (q.float() * cos[:, None] + half.float() * sin[:, None]).bfloat16()
    assert (expected[..., :36] == 1.015625).all()
    for result in rotated:
        assert torch.equal(result, expected)
