# Copyright (c) OpenMMLab. All rights reserved.
"""Full-coverage check of checkpoint-engine IPC updates into an empty dense
Qwen3.5 and its MTP draft."""
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3_5Config
from transformers import Qwen3_5ForConditionalGeneration as HFQwen3_5

from lmdeploy.pytorch.model_inputs import StepContextManager
from lmdeploy.pytorch.models.qwen3_5 import Qwen3_5ForConditionalGeneration
from lmdeploy.pytorch.models.qwen3_5_mtp import Qwen3_5MTPModel


def _config():
    return Qwen3_5Config(
        vision_config=dict(depth=1, hidden_size=144, num_heads=2, out_hidden_size=64, intermediate_size=192,
                           num_position_embeddings=16, patch_size=2, temporal_patch_size=2),
        text_config=dict(hidden_size=64, vocab_size=32, num_hidden_layers=2, intermediate_size=128,
                         layer_types=['linear_attention', 'full_attention'], num_attention_heads=1,
                         num_key_value_heads=1, head_dim=64, linear_num_key_heads=2, linear_num_value_heads=2,
                         linear_key_head_dim=16, linear_value_head_dim=16, attn_output_gate=True))


def _mtp_weights():
    """The 15 MTP tensors a Qwen3.5 checkpoint carries, in HF names."""
    torch.manual_seed(1)
    hidden, inter = 64, 128
    gate_q = hidden * 2  # attn_output_gate doubles the query projection
    shapes = {
        'mtp.layers.0.input_layernorm.weight': (hidden, ),
        'mtp.layers.0.post_attention_layernorm.weight': (hidden, ),
        'mtp.layers.0.mlp.down_proj.weight': (hidden, inter),
        'mtp.layers.0.mlp.gate_proj.weight': (inter, hidden),
        'mtp.layers.0.mlp.up_proj.weight': (inter, hidden),
        'mtp.layers.0.self_attn.k_norm.weight': (hidden, ),
        'mtp.layers.0.self_attn.k_proj.weight': (hidden, hidden),
        'mtp.layers.0.self_attn.o_proj.weight': (hidden, hidden),
        'mtp.layers.0.self_attn.q_norm.weight': (hidden, ),
        'mtp.layers.0.self_attn.q_proj.weight': (gate_q, hidden),
        'mtp.layers.0.self_attn.v_proj.weight': (hidden, hidden),
        'mtp.fc.weight': (hidden, hidden * 2),
        'mtp.norm.weight': (hidden, ),
        'mtp.pre_fc_norm_embedding.weight': (hidden, ),
        'mtp.pre_fc_norm_hidden.weight': (hidden, ),
    }
    return [(name, torch.randn(shape).to(torch.bfloat16)) for name, shape in shapes.items()]


@pytest.fixture(scope='module')
def hf_weights():
    """The full HF tensor stream XTuner publishes for an MTP-trained actor."""
    torch.manual_seed(0)
    weights = [(name, tensor.to(torch.bfloat16)) for name, tensor in HFQwen3_5(_config()).state_dict().items()]
    return weights + _mtp_weights()


def _model():
    return Qwen3_5ForConditionalGeneration(_config(), StepContextManager(), dtype=torch.bfloat16, device='cpu')


def _draft(target=None):
    config = _config()
    config.text_config.mtp_num_hidden_layers = 1
    draft = Qwen3_5MTPModel(config, StepContextManager(), dtype=torch.bfloat16, device='cpu')
    # The draft reads the target's embedding table instead of loading a copy.
    draft.set_input_embeddings((_model() if target is None else target).get_input_embeddings())
    return draft


def _without(weights, *suffixes):
    return [(name, tensor) for name, tensor in weights if not name.endswith(suffixes)]


def test_full_stream_covers_every_shard(hf_weights):
    model = _model()
    with model.track_weight_coverage() as coverage:
        # Buckets arrive one load_weights call at a time.
        for i in range(0, len(hf_weights), 7):
            model.load_weights(iter(hf_weights[i:i + 7]))
    assert coverage.missing() == []
    assert ('model.language_model.layers.1.self_attn.qkv_proj.weight', 'k') in coverage.loaded
    assert ('model.visual.blocks.0.attn.qkv.weight', 'v') in coverage.loaded
    assert model._weight_coverage is None


@pytest.mark.parametrize('dropped, expected', [
    ('layers.1.self_attn.k_proj.weight', "model.language_model.layers.1.self_attn.qkv_proj.weight['k']"),
    ('layers.0.mlp.up_proj.weight', 'model.language_model.layers.0.mlp.gate_up_proj.weight[1]'),
    ('layers.0.linear_attn.in_proj_a.weight', "model.language_model.layers.0.linear_attn.in_proj_ba.weight['a']"),
    ('layers.0.linear_attn.A_log', 'model.language_model.layers.0.linear_attn.A_log'),
    ('visual.blocks.0.attn.qkv.bias', "model.visual.blocks.0.attn.qkv.bias['q', 'k', 'v']"),
    ('visual.merger.linear_fc2.weight', 'model.visual.merger.linear_fc2.weight'),
    ('lm_head.weight', 'lm_head.weight'),
])
def test_missing_shard_is_reported(hf_weights, dropped, expected):
    model = _model()
    with model.track_weight_coverage() as coverage:
        model.load_weights(iter(_without(hf_weights, dropped)))
    assert coverage.missing() == [expected]


def test_tied_lm_head_and_mtp_are_not_required(hf_weights):
    config = _config()
    config.tie_word_embeddings = True
    model = Qwen3_5ForConditionalGeneration(config, StepContextManager(), dtype=torch.bfloat16, device='cpu')
    with model.track_weight_coverage() as coverage:
        model.load_weights(iter(_without(hf_weights, 'lm_head.weight')))
    assert coverage.missing() == []
    assert 'lm_head.weight' not in coverage.required
    assert not any(name.startswith('mtp.') for name, _ in coverage.loaded)


def test_subclass_loaders_are_not_tracked():

    class _Subclass(Qwen3_5ForConditionalGeneration):
        pass

    model = _Subclass(_config(), StepContextManager(), dtype=torch.bfloat16, device='cpu')
    with model.track_weight_coverage() as coverage:
        assert coverage is None


def test_draft_tracks_every_shard_its_loader_writes():
    draft = _draft()
    weights = _mtp_weights()
    with draft.track_weight_coverage() as coverage:
        for i in range(0, len(weights), 4):
            draft.load_weights(iter(weights[i:i + 4]))
    assert coverage.missing() == []
    assert len(coverage.required) == 12
    # The embedding table is the target's, set after construction.
    assert 'model.embed_tokens.weight' not in coverage.required
    assert ('model.layers.0.self_attn.qkv_proj.weight', 'q') in coverage.loaded
    assert ('model.layers.0.self_attn.qkv_proj.weight', 'v') in coverage.loaded
    assert ('model.layers.0.mlp.gate_up_proj.weight', 1) in coverage.loaded
    assert draft._weight_coverage is None


@pytest.mark.parametrize('dropped, expected', [
    ('mtp.layers.0.self_attn.v_proj.weight', "model.layers.0.self_attn.qkv_proj.weight['v']"),
    ('mtp.layers.0.mlp.up_proj.weight', 'model.layers.0.mlp.gate_up_proj.weight[1]'),
    ('mtp.fc.weight', 'model.fc.weight'),
    ('mtp.norm.weight', 'model.norm.weight'),
])
def test_draft_missing_shard_is_reported(dropped, expected):
    draft = _draft()
    with draft.track_weight_coverage() as coverage:
        draft.load_weights(iter(_without(_mtp_weights(), dropped)))
    assert coverage.missing() == [expected]


def test_draft_ignores_target_weights(hf_weights):
    draft = _draft()
    target_only = [(name, tensor) for name, tensor in hf_weights if not name.startswith('mtp.')]
    with draft.track_weight_coverage() as coverage:
        draft.load_weights(iter(target_only))
    assert coverage.loaded == set()
    assert len(coverage.missing()) == 12


def test_draft_subclass_loaders_are_not_tracked():

    class _Subclass(Qwen3_5MTPModel):
        pass

    config = _config()
    config.text_config.mtp_num_hidden_layers = 1
    draft = _Subclass(config, StepContextManager(), dtype=torch.bfloat16, device='cpu')
    with draft.track_weight_coverage() as coverage:
        assert coverage is None


def _moe_draft(local_experts=None):
    """A Qwen3.5 MoE draft; ``local_experts`` stands in for its expert-parallel shard."""
    config = _config()
    config.text_config.mtp_num_hidden_layers = 1
    config.text_config.num_experts = 4
    config.text_config.num_experts_per_tok = 2
    config.text_config.moe_intermediate_size = 32
    config.text_config.shared_expert_intermediate_size = 32
    draft = Qwen3_5MTPModel(config, StepContextManager(), dtype=torch.bfloat16, device='cpu')
    draft.set_input_embeddings(_model().get_input_embeddings())
    if local_experts is not None:
        experts = draft.model.layers['0'].mlp.experts
        experts.expert_list = local_experts
        for part in (experts.gate_up, experts.down):
            part.expert_list = local_experts
            part.setup_weight_loader()
    return draft


def _moe_mtp_weights(num_experts=4):
    """XTuner splits the MoE draft's fused experts into per-expert HF tensors."""
    torch.manual_seed(2)
    shapes = {
        'mtp.layers.0.mlp.gate.weight': (num_experts, 64),
        'mtp.layers.0.mlp.shared_expert.gate_proj.weight': (32, 64),
        'mtp.layers.0.mlp.shared_expert.up_proj.weight': (32, 64),
        'mtp.layers.0.mlp.shared_expert.down_proj.weight': (64, 32),
        'mtp.layers.0.mlp.shared_expert_gate.weight': (1, 64),
    }
    for expert in range(num_experts):
        shapes.update({
            f'mtp.layers.0.mlp.experts.{expert}.gate_proj.weight': (32, 64),
            f'mtp.layers.0.mlp.experts.{expert}.up_proj.weight': (32, 64),
            f'mtp.layers.0.mlp.experts.{expert}.down_proj.weight': (64, 32),
        })
    dense = [(name, tensor) for name, tensor in _mtp_weights() if '.mlp.' not in name]
    return dense + [(name, torch.randn(shape).to(torch.bfloat16)) for name, shape in shapes.items()]


@pytest.mark.parametrize('local', [None, [1, 3]])
def test_moe_draft_requires_the_experts_its_loader_writes(local):
    weights = _moe_mtp_weights()
    draft = _moe_draft(local)
    with draft.track_weight_coverage() as coverage:
        draft.load_weights(iter(weights))
    assert coverage.missing() == []
    required = coverage.required['model.layers.0.mlp.experts.down.weight']
    assert sorted({expert for expert, _ in required}) == (list(range(4)) if local is None else local)
    draft = _moe_draft(local)
    with draft.track_weight_coverage() as coverage:
        draft.load_weights(iter(_without(weights, 'mtp.layers.0.mlp.experts.0.down_proj.weight')))
    # A shard that holds other experts does not wait for them.
    lacking = [] if local == [1, 3] else ["model.layers.0.mlp.experts.down.weight[(0, 'down')]"]
    assert coverage.missing() == lacking


class TestIPCUpdate:
    """The agent's IPC path over a fake checkpoint-engine worker."""

    @staticmethod
    def _agent(model, need_full_load, draft=None):
        from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent
        from lmdeploy.pytorch.spec_decode.base import BaseSpecModelAgent

        agent = BaseModelAgent.__new__(BaseModelAgent)
        agent.rank = 0
        agent.cache_config = SimpleNamespace(kv_transfer_config=None)
        agent.patched_model = SimpleNamespace(get_model=lambda: model)
        agent.spec_agent = BaseSpecModelAgent.__new__(BaseSpecModelAgent)
        agent.spec_agent._enabled = draft is not None
        agent.spec_agent.method = 'qwen3_5_mtp'
        agent.spec_agent.get_model = lambda: draft
        agent.memdecode_agent = None
        agent._checkpoint_engine_zmq_ctx = None
        agent.state = SimpleNamespace(is_sleeping=True)
        agent._weights_need_full_load = need_full_load

        @contextmanager
        def _all_context():
            yield

        agent.all_context = _all_context
        agent.reset_graph_runner = lambda: None
        return agent

    @staticmethod
    def _update(monkeypatch, agent, weights):
        from lmdeploy.pytorch.engine.model_agent import agent as agent_module
        from lmdeploy.serve.openai.protocol import UpdateWeightsFromIPCRequest

        finalized = []

        def _worker(_ctx, _handle, device_id, *, run, post_hook):
            for i in range(0, len(weights), 5):
                run(weights[i:i + 5])
            post_hook()
            finalized.append(True)

        modules = {
            'zmq': SimpleNamespace(Context=object),
            'checkpoint_engine.worker': SimpleNamespace(update_weights_from_ipc=_worker),
        }
        monkeypatch.setattr(agent_module.importlib, 'import_module', lambda name: modules[name])
        # Backend weight finalisation needs CUDA; its ordering is covered in test_model_agent.py.
        monkeypatch.setattr(agent_module, 'process_weights_after_loading', lambda _model: None)
        monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
        monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda _device: SimpleNamespace(uuid='u'))
        monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
        monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
        success, message = agent.update_weights_from_ipc(UpdateWeightsFromIPCRequest(zmq_handles={'GPU-u': 'ipc://x'}))
        return success, message, bool(finalized)

    def test_empty_model_rejects_an_incomplete_update(self, monkeypatch, hf_weights):
        agent = self._agent(_model(), need_full_load=True)
        success, message, finalized = self._update(monkeypatch, agent,
                                                   _without(hf_weights, 'layers.1.self_attn.v_proj.weight'))
        assert not success and not finalized
        assert "qkv_proj.weight['v']" in message
        assert agent._weights_need_full_load
        assert agent.patched_model.get_model()._weight_coverage is None

    def test_empty_model_accepts_the_full_actor(self, monkeypatch, hf_weights):
        agent = self._agent(_model(), need_full_load=True)
        success, message, finalized = self._update(monkeypatch, agent, hf_weights)
        assert success and finalized, message
        assert not agent._weights_need_full_load

    def test_loaded_model_still_takes_partial_updates(self, monkeypatch, hf_weights):
        agent = self._agent(_model(), need_full_load=False)
        success, message, finalized = self._update(monkeypatch, agent,
                                                   [(n, t) for n, t in hf_weights if 'language_model' in n])
        assert success and finalized, message

    def test_empty_draft_rejects_an_incomplete_update(self, monkeypatch, hf_weights):
        model = _model()
        draft = _draft(model)
        agent = self._agent(model, need_full_load=True, draft=draft)
        success, message, finalized = self._update(monkeypatch, agent,
                                                   _without(hf_weights, 'mtp.layers.0.mlp.up_proj.weight'))
        assert not success and not finalized
        assert 'draft' in message and 'gate_up_proj.weight[1]' in message
        assert agent._weights_need_full_load
        assert model._weight_coverage is None and draft._weight_coverage is None

    def test_empty_draft_still_checks_the_target(self, monkeypatch, hf_weights):
        model = _model()
        agent = self._agent(model, need_full_load=True, draft=_draft(model))
        success, message, finalized = self._update(monkeypatch, agent,
                                                   _without(hf_weights, 'layers.1.self_attn.v_proj.weight'))
        assert not success and not finalized
        assert 'main' in message and "qkv_proj.weight['v']" in message

    def test_empty_draft_accepts_the_full_actor(self, monkeypatch, hf_weights):
        model = _model()
        draft = _draft(model)
        agent = self._agent(model, need_full_load=True, draft=draft)
        success, message, finalized = self._update(monkeypatch, agent, hf_weights)
        assert success and finalized, message
        assert not agent._weights_need_full_load
        published = dict(_mtp_weights())
        params = dict(draft.named_parameters())
        torch.testing.assert_close(params['model.layers.0.mlp.down_proj.weight'].data,
                                   published['mtp.layers.0.mlp.down_proj.weight'], rtol=0, atol=0)
        torch.testing.assert_close(params['model.fc.weight'].data, published['mtp.fc.weight'], rtol=0, atol=0)
        # q, k, v shards of the fused projection come from their own tensors.
        qkv = params['model.layers.0.self_attn.qkv_proj.weight'].data
        torch.testing.assert_close(qkv[128:192], published['mtp.layers.0.self_attn.k_proj.weight'], rtol=0, atol=0)
        torch.testing.assert_close(qkv[192:], published['mtp.layers.0.self_attn.v_proj.weight'], rtol=0, atol=0)

    def test_draft_loaded_from_disk_takes_partial_updates(self, monkeypatch, hf_weights):
        # An engine that loaded the checkpoint itself has both models populated;
        # the next publication may carry target tensors only.
        model = _model()
        agent = self._agent(model, need_full_load=False, draft=_draft(model))
        success, message, finalized = self._update(monkeypatch, agent,
                                                   [(n, t) for n, t in hf_weights if not n.startswith('mtp.')])
        assert success and finalized, message
