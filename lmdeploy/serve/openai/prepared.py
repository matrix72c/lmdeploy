# Copyright (c) OpenMMLab. All rights reserved.
"""Final token IDs and prepared image patches, without an image loader or tokenizer."""

import asyncio
import hashlib
import json
from dataclasses import dataclass
from typing import Annotated, Any, Literal

import numpy as np
import torch
from fastapi import Request
from pydantic import BaseModel, ConfigDict, Field, PositiveInt

from lmdeploy.messages import PytorchEngineConfig
from lmdeploy.pytorch.disagg.config import EngineRole
from lmdeploy.serve.core.exceptions import ErrorCode, RequestError
from lmdeploy.serve.openai.protocol import GenerateReqInput
from lmdeploy.vl.constants import Modality

_MAX_HEADER = 4 << 20
_MAX_BYTES = 384 << 20
_MAX_VISUAL_TOKENS = 16384
_GENERATION_FIELDS = {
    'input_ids', 'max_tokens', 'temperature', 'top_p', 'top_k', 'stop_token_ids', 'return_logprob',
    'skip_special_tokens', 'include_stop_str_in_output', 'stream', 'return_routed_experts',
    'routed_experts_start_len', 'top_logprobs_num', 'top_logprobs_format', 'logprob_start_len',
}
_Digest = Annotated[str, Field(pattern=r'^[0-9a-f]{64}$')]


class _Image(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid')
    start: int = Field(ge=0)
    end: PositiveInt
    grid_thw: tuple[PositiveInt, PositiveInt, PositiveInt]
    shape: tuple[PositiveInt, PositiveInt]
    tensor_digest: _Digest


class _Manifest(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid')
    format: Literal['qwen_grid_v1']
    dtype: Literal['<f4']
    processor_id: _Digest
    generation: dict[str, Any]
    images: list[_Image] = Field(min_length=1, max_length=64)

    def validate_input(self, config, session_len):
        if not self.generation.keys() <= _GENERATION_FIELDS:
            raise ValueError
        request = GenerateReqInput.model_validate(self.generation, strict=True)
        ids = request.input_ids
        if not ids or len(ids) >= session_len or min(ids) < 0 or max(ids) >= config.text_config.vocab_size:
            raise ValueError
        vision = config.vision_config
        width = vision.in_channels * vision.temporal_patch_size * vision.patch_size**2
        start, pad, end = config.vision_start_token_id, config.image_token_id, config.vision_end_token_id
        reserved = {start, pad, end, config.video_token_id}
        unique = {}
        at = tokens = nbytes = 0
        for image in self.images:
            t, h, w = image.grid_thw
            if t != 1 or h % 2 or w % 2 or image.shape != (h * w, width):
                raise ValueError
            count = h * w // 4
            tokens += count
            if image.tensor_digest not in unique:
                nbytes += h * w * width * 4
            if tokens > _MAX_VISUAL_TOKENS or nbytes > _MAX_BYTES:
                raise ValueError
            if image.start < at or image.end > len(ids) or image.end - image.start != count + 2:
                raise ValueError
            if (not reserved.isdisjoint(ids[at:image.start])
                    or ids[image.start:image.end] != [start, *([pad] * count), end]):
                raise ValueError
            previous = unique.setdefault(image.tensor_digest, image)
            if previous.grid_thw != image.grid_thw:
                raise ValueError
            at = image.end
        if not reserved.isdisjoint(ids[at:]):
            raise ValueError
        return request, unique


@dataclass
class PreparedImages:
    manifest: _Manifest
    tensors: dict[str, torch.Tensor]
    pad: int

    def bind(self, inputs: dict) -> str:
        images = self.manifest.images
        inputs['multimodal'] = [
            dict(modality=Modality.IMAGE,
                 image_grid_thw=torch.tensor(image.grid_thw, dtype=torch.long, device='cpu'),
                 pixel_values=self.tensors[image.tensor_digest],
                 offset=(image.start + 1, image.end - 1),
                 image_token_id=self.pad) for image in images
        ]
        self.tensors.clear()
        verified = {}
        layout = []
        for image, item in zip(images, inputs['multimodal'], strict=True):
            pixels = item['pixel_values']
            grid = item['image_grid_thw'].tolist()
            if id(pixels) not in verified:
                array = pixels.numpy()
                digest = hashlib.sha256(json.dumps(['pixel_values', array.dtype.str, array.shape, grid]).encode())
                digest.update(memoryview(array))
                if not np.isfinite(array).all():
                    raise ValueError('Non-finite prepared image.')
                verified[id(pixels)] = digest.hexdigest()
            actual = verified[id(pixels)]
            if actual != image.tensor_digest:
                raise ValueError('Prepared image digest mismatch.')
            left, right = item['offset']
            layout.append([left - 1, right + 1, grid, actual])
        identity = [self.manifest.format, self.manifest.processor_id, inputs['input_ids'], layout]
        return hashlib.sha256(json.dumps(identity, separators=(',', ':')).encode()).hexdigest()


class _Frames:
    def __init__(self, request: Request):
        self.stream = request.stream()
        self.pending = memoryview(b'')

    async def read(self, size: int) -> bytearray:
        data = bytearray()
        while len(data) < size:
            if not self.pending:
                chunk = await anext(self.stream, None)
                if not chunk:
                    raise ValueError
                self.pending = memoryview(chunk)
            take = min(size - len(data), len(self.pending))
            data.extend(self.pending[:take])
            self.pending = self.pending[take:]
        return data


async def read_prepared(raw_request: Request, server_context, check_request) -> tuple[GenerateReqInput, PreparedImages]:
    engine = server_context.async_engine
    backend = server_context.engine_config
    if not isinstance(backend, PytorchEngineConfig) or backend.role != EngineRole.Hybrid or backend.language_model_only:
        raise RequestError(ErrorCode.UNSUPPORTED_FEATURE, 'Prepared images require a unified vision PyTorch engine.')
    config = await engine.engine.get_prepared_image_config()
    if config is None or config.vision_config.spatial_merge_size != 2:
        raise RequestError(ErrorCode.UNSUPPORTED_FEATURE, 'No compatible image input processor.')
    try:
        if raw_request.headers.get('content-type') != 'application/octet-stream':
            raise ValueError
        frames = _Frames(raw_request)
        size = int.from_bytes(await frames.read(4), 'big')
        if not 0 < size <= _MAX_HEADER:
            raise ValueError
        manifest = await asyncio.to_thread(_Manifest.model_validate_json, await frames.read(size))
        request, unique = await asyncio.to_thread(manifest.validate_input, config, engine.session_len)
        error = check_request(request, server_context)
        if error:
            raise RequestError(ErrorCode.INVALID_REQUEST, error)
        tensors = {}
        for key, image in unique.items():
            data = await frames.read(image.shape[0] * image.shape[1] * 4)
            tensors[key] = torch.from_numpy(np.frombuffer(data, dtype='<f4').reshape(image.shape))
        if frames.pending or await anext(frames.stream, None):
            raise ValueError
    except ValueError:
        raise RequestError(ErrorCode.INVALID_REQUEST, 'Invalid prepared image request.') from None
    return request, PreparedImages(manifest, tensors, config.image_token_id)
