# Copyright (c) OpenMMLab. All rights reserved.
"""Full-coverage check of checkpoint-engine IPC updates into an empty dense
Qwen3.5."""
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3_5Config
from transformers import Qwen3_5ForConditionalGeneration as HFQwen3_5

from lmdeploy.pytorch.model_inputs import StepContextManager
from lmdeploy.pytorch.models.qwen3_5 import Qwen3_5ForConditionalGeneration


def _config():
    return Qwen3_5Config(
        vision_config=dict(depth=1, hidden_size=144, num_heads=2, out_hidden_size=64, intermediate_size=192,
                           num_position_embeddings=16, patch_size=2, temporal_patch_size=2),
        text_config=dict(hidden_size=64, vocab_size=32, num_hidden_layers=2, intermediate_size=128,
                         layer_types=['linear_attention', 'full_attention'], num_attention_heads=1,
                         num_key_value_heads=1, head_dim=64, linear_num_key_heads=2, linear_num_value_heads=2,
                         linear_key_head_dim=16, linear_value_head_dim=16, attn_output_gate=True))


@pytest.fixture(scope='module')
def hf_weights():
    """The full HF tensor stream XTuner publishes, plus an MTP tensor."""
    torch.manual_seed(0)
    weights = [(name, tensor.to(torch.bfloat16)) for name, tensor in HFQwen3_5(_config()).state_dict().items()]
    return weights + [('mtp.layers.0.mlp.up_proj.weight', torch.zeros(128, 64, dtype=torch.bfloat16))]


def _model():
    return Qwen3_5ForConditionalGeneration(_config(), StepContextManager(), dtype=torch.bfloat16, device='cpu')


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


class TestIPCUpdate:
    """The agent's IPC path over a fake checkpoint-engine worker."""

    @staticmethod
    def _agent(model, need_full_load):
        from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent
        from lmdeploy.pytorch.spec_decode.base import BaseSpecModelAgent

        agent = BaseModelAgent.__new__(BaseModelAgent)
        agent.rank = 0
        agent.cache_config = SimpleNamespace(kv_transfer_config=None)
        agent.patched_model = SimpleNamespace(get_model=lambda: model)
        agent.spec_agent = BaseSpecModelAgent.__new__(BaseSpecModelAgent)
        agent.spec_agent._enabled = False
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
