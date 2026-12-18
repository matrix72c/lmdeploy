# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest
from fastapi import Request

from lmdeploy.messages import PytorchEngineConfig
from lmdeploy.pytorch.disagg.config import EngineRole
from lmdeploy.serve.core.exceptions import ErrorCode, RequestError
from lmdeploy.serve.managers import SessionManager
from lmdeploy.serve.openai import prepared
from lmdeploy.serve.openai.endpoints.generate import check_request


@pytest.fixture
def context():
    config = SimpleNamespace(vision_start_token_id=10, image_token_id=11, vision_end_token_id=12, video_token_id=13,
                             text_config=SimpleNamespace(vocab_size=32),
                             vision_config=SimpleNamespace(in_channels=3, patch_size=1, temporal_patch_size=1,
                                                           spatial_merge_size=2))
    backend = SimpleNamespace(get_prepared_image_config=AsyncMock(return_value=config))
    return SimpleNamespace(async_engine=SimpleNamespace(engine=backend, session_len=16),
                           engine_config=PytorchEngineConfig(), session_manager=SessionManager())


@pytest.fixture
def pixels():
    return np.arange(24, dtype='<f4').reshape(8, 3)


@pytest.fixture
def manifest(pixels):
    grid = [1, 2, 4]
    meta = json.dumps(['pixel_values', '<f4', [8, 3], grid]).encode()
    digest = hashlib.sha256(meta + pixels.tobytes()).hexdigest()
    image = dict(grid_thw=grid, shape=[8, 3], tensor_digest=digest)
    return dict(format='qwen_grid_v1', dtype='<f4', processor_id='f' * 64,
                generation=dict(input_ids=[1, 10, 11, 11, 12, 2, 10, 11, 11, 12, 3]),
                images=[dict(image, start=1, end=5), dict(image, start=6, end=10)])


def _header(manifest):
    data = json.dumps(manifest).encode()
    return len(data).to_bytes(4, 'big') + data


def _read(context, *chunks, content_type=b'application/octet-stream', require_early_rejection=False):
    stream = iter(chunks)

    async def receive():
        chunk = next(stream, None)
        if require_early_rejection:
            assert chunk is not None, 'invalid manifest caused a tensor read'
        return dict(type='http.request', body=chunk or b'', more_body=chunk is not None)

    request = Request(dict(type='http', headers=[(b'content-type', content_type)]), receive)
    return asyncio.run(prepared.read_prepared(request, context, check_request))


@pytest.mark.parametrize('step', [1, 3, 127, 4096])
def test_arbitrary_frames_and_repeated_tensor(context, manifest, pixels, step, monkeypatch):
    monkeypatch.setattr(prepared, '_MAX_BYTES', pixels.nbytes)
    body = _header(manifest) + pixels.tobytes()
    request, images = _read(context, *(body[i:i + step] for i in range(0, len(body), step)))
    inputs = dict(input_ids=request.input_ids)
    digest = images.bind(inputs)
    a, b = inputs['multimodal']
    assert a['pixel_values'] is b['pixel_values']
    np.testing.assert_array_equal(a['pixel_values'].numpy(), pixels)
    assert [a['offset'], b['offset']] == [(2, 4), (7, 9)]
    assert not images.tensors
    layout = [[i['start'], i['end'], i['grid_thw'], i['tensor_digest']] for i in manifest['images']]
    identity = ['qwen_grid_v1', 'f' * 64, request.input_ids, layout]
    assert digest == hashlib.sha256(json.dumps(identity, separators=(',', ':')).encode()).hexdigest()


@pytest.mark.parametrize('path,value', [
    ('format', 'other'), ('dtype', '<f2'), ('processor_id', 'short'), ('unknown', True), ('images', []),
    ('generation.prompt', 'private'), ('generation.image_data', 'private'), ('generation.media_io_kwargs', {}),
    ('generation.mm_processor_kwargs', {}), ('generation.with_cache', True), ('generation.preserve_cache', True),
    ('generation.migration_request', {}), ('generation.temperature', 5), ('generation.max_tokens', -1),
    ('generation.input_ids', [1] * 16), ('generation.input_ids', []), ('generation.input_ids.0', 32),
    ('generation.input_ids.0', -1), ('generation.input_ids.0', True), ('generation.input_ids.0', 10),
    ('generation.input_ids.2', 9), ('generation.input_ids.4', 1), ('generation.input_ids.5', 11),
    ('generation.input_ids.10', 13), ('images.0.grid_thw', [2, 2, 4]), ('images.0.grid_thw', [1, 1, 8]),
    ('images.0.shape', [8, 4]), ('images.0.shape', [7, 3]), ('images.0.tensor_digest', 'x' * 64),
    ('images.1.grid_thw', [1, 4, 2]), ('images.0.end', 4), ('images.1.start', 3), ('images.1.end', 15),
    ('images.1.content_hash', 'private'), ('images.1.path', 'private'),
])
def test_bad_manifest_rejected_before_reading_pixels(context, manifest, path, value):
    *parents, key = path.split('.')
    target = manifest
    for part in parents:
        target = target[int(part) if isinstance(target, list) else part]
    target[int(key) if isinstance(target, list) else key] = value
    with pytest.raises(RequestError) as exc:
        _read(context, _header(manifest), require_early_rejection=True)
    assert exc.value.code == ErrorCode.INVALID_REQUEST
    assert 'private' not in exc.value.message


@pytest.mark.parametrize('limit,value', [('_MAX_BYTES', 95), ('_MAX_VISUAL_TOKENS', 3)])
def test_budgets_before_tensor_read(context, manifest, monkeypatch, limit, value):
    monkeypatch.setattr(prepared, limit, value)
    with pytest.raises(RequestError):
        _read(context, _header(manifest), require_early_rejection=True)


@pytest.mark.parametrize('data', [b'', b'\x00\x00', bytes(4), (2**22 + 1).to_bytes(4, 'big'),
                                  b'\x00\x00\x00\x01{', b'\x00\x00\x00\x09{}'])
def test_bad_header(context, data):
    with pytest.raises(RequestError) as exc:
        _read(context, data)
    assert exc.value.code == ErrorCode.INVALID_REQUEST


def test_exact_frame_length_and_content_type(context, manifest, pixels):
    body = _header(manifest) + pixels.tobytes()
    for chunks in [(body[:-1],), (body + b'x',), (body, b'x'), (body, pixels.tobytes())]:
        with pytest.raises(RequestError):
            _read(context, *chunks)
    with pytest.raises(RequestError):
        _read(context, content_type=b'application/json', require_early_rejection=True)


@pytest.mark.parametrize('role', [EngineRole.Prefill, EngineRole.Decode, EngineRole.Hybrid])
def test_unsupported_backend_rejected_before_reading_body(context, role):
    context.engine_config.role = role
    context.engine_config.language_model_only = role == EngineRole.Hybrid
    with pytest.raises(RequestError) as exc:
        _read(context, require_early_rejection=True)
    assert exc.value.code == ErrorCode.UNSUPPORTED_FEATURE
    context.async_engine.engine.get_prepared_image_config.assert_not_awaited()
