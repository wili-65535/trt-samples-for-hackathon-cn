# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from collections import deque
from pathlib import Path

import numpy as np
import tensorrt as trt
import torch
from tensorrt_cookbook import TRTWrapperV1

OUTPUT = Path(__file__).resolve().parent / "output"
SLOTS, CAPACITY, WIDTH, VOCAB = 2, 8, 16, 32
INPUTS = ("token", "position", "key", "value")
# (arrival step, first token, number of generated tokens)
REQUESTS = ((0, 3, 4), (1, 7, 2), (2, 9, 3), (3, 11, 2))


class BatchedDecoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(VOCAB, WIDTH)
        self.qkv = torch.nn.Linear(WIDTH, WIDTH * 3)
        self.head = torch.nn.Linear(WIDTH, VOCAB)

    def forward(self, token, position, key, value):
        q, new_k, new_v = self.qkv(self.embedding(token)).chunk(3, dim=-1)
        positions = torch.arange(CAPACITY, device=token.device)[None, :]
        update = (positions == position[:, None])[:, :, None]
        key = torch.where(update, new_k[:, None, :], key)
        value = torch.where(update, new_v[:, None, :], value)
        scores = (q[:, None, :] @ key.transpose(-1, -2) / WIDTH**0.5).squeeze(1)
        scores = scores.masked_fill(positions > position[:, None], -1e9)
        attended = scores.softmax(-1)[:, None, :] @ value
        return self.head(attended.squeeze(1)), key, value


def build(model):
    path = OUTPUT / "batched_decoder.onnx"
    path.unlink(missing_ok=True)
    batch = torch.export.Dim("batch", min=1, max=SLOTS)
    # Export with two requests to prevent a singleton dimension from being specialized.
    args = (torch.zeros(2, dtype=torch.int32), torch.zeros(2, dtype=torch.int32),
            torch.zeros(2, CAPACITY, WIDTH), torch.zeros(2, CAPACITY, WIDTH))
    exported = torch.export.export(model, args, dynamic_shapes=tuple({0: batch} for _ in args))
    torch.onnx.export(exported, (), path, input_names=INPUTS,
                      output_names=("logits", "next_key", "next_value"), external_data=False)
    tw = TRTWrapperV1(logger=trt.Logger.WARNING)
    parser = trt.OnnxParser(tw.network, tw.logger)
    if not parser.parse_from_file(str(path)):
        errors = "\n".join(str(parser.get_error(index)) for index in range(parser.num_errors))
        raise RuntimeError(errors)
    for name, arg in zip(INPUTS, args):
        tw.profile.set_shape(name, (1, *arg.shape[1:]), (SLOTS, *arg.shape[1:]), (SLOTS, *arg.shape[1:]))
    tw.builder_config.clear_flag(trt.BuilderFlag.TF32)
    assert tw.build()
    return tw


def run(runners, stream, continuous, requests=REQUESTS):
    waiting = deque(enumerate(requests))
    slots = [None] * SLOTS
    used = set()
    tokens = np.zeros(SLOTS, np.int32)
    lengths = np.zeros(SLOTS, np.int32)
    keys = np.zeros((SLOTS, CAPACITY, WIDTH), np.float32)
    values = np.zeros_like(keys)
    generated = {index: [] for index in range(len(requests))}
    step = calls = reused = joins = 0
    while waiting or any(slot is not None for slot in slots):
        if continuous or all(slot is None for slot in slots):
            already_running = any(slot is not None for slot in slots)
            for slot in range(SLOTS):
                if slots[slot] is not None or not waiting or waiting[0][1][0] > step:
                    continue
                index, (_, token, limit) = waiting.popleft()
                reused += slot in used
                joins += already_running
                used.add(slot)
                slots[slot] = index, limit
                tokens[slot], lengths[slot] = token, 0
                keys[slot].fill(0)
                values[slot].fill(0)
                print(f"continuous={continuous} step={step}, request={index} joins slot={slot}")
        active = [slot for slot in range(SLOTS) if slots[slot] is not None]
        if active:
            feeds = dict(token=tokens[active], position=lengths[active], key=keys[active], value=values[active])
            runner = runners[len(active)]
            if runner.context is None:
                runner.setup(feeds, b_print_io=False)
            else:
                # This context always handles the same batch size, so reuse its host and device buffers.
                for name, data in feeds.items():
                    np.copyto(runner.buffer[name][0], data)
            runner.infer(b_print_io=False, stream=stream.cuda_stream)
            calls += 1
            print(f"continuous={continuous} step={step}, active batch={len(active)}")
            keys[active] = runner.buffer["next_key"][0]
            values[active] = runner.buffer["next_value"][0]
            tokens[active] = runner.buffer["logits"][0].argmax(-1)
            lengths[active] += 1
            for slot in active:
                index, limit = slots[slot]
                generated[index].append(int(tokens[slot]))
                if len(generated[index]) == limit:
                    print(f"continuous={continuous} step={step}, request={index} releases slot={slot}")
                    slots[slot] = None
        step += 1
    return list(generated.values()), calls, reused, joins


@torch.inference_mode()
def main():
    OUTPUT.mkdir(exist_ok=True)
    torch.manual_seed(0)
    model = BatchedDecoder().eval()
    runner = build(model)
    runner.runtime = trt.Runtime(runner.logger)
    runner.engine = runner.runtime.deserialize_cuda_engine(runner.engine_bytes)
    assert runner.engine is not None
    runners = {1: runner}
    for size in range(2, SLOTS + 1):
        per_batch = TRTWrapperV1(logger=runner.logger)
        per_batch.runtime, per_batch.engine = runner.runtime, runner.engine
        runners[size] = per_batch
    stream = torch.cuda.Stream()
    fixed, fixed_calls, _, _ = run(runners, stream, False)
    continuous, continuous_calls, reused, joins = run(runners, stream, True)
    single = [run(runners, stream, False, ((0, token, limit),))[0][0] for _, token, limit in REQUESTS]
    assert continuous == fixed == single
    assert reused and joins
    # Independent eager execution also checks actual TensorRT token generation.
    for (_, token, limit), expected in zip(REQUESTS, single):
        key = torch.zeros(1, CAPACITY, WIDTH)
        value = torch.zeros_like(key)
        actual = []
        for position in range(limit):
            logits, key, value = model(torch.tensor([token]), torch.tensor([position]), key, value)
            token = int(logits.argmax(-1))
            actual.append(token)
        assert actual == expected
    print(f"Fixed batch calls={fixed_calls}, continuous calls={continuous_calls}, "
          f"slot reuses={reused}, mid-flight joins={joins}; greedy tokens verified")


if __name__ == "__main__":
    main()
