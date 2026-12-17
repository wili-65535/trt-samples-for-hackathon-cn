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

from dataclasses import dataclass

import tensorrt as trt
import torch

SHAPE = (1024, 1024)
REQUESTS = 12


@dataclass
class Slot:
    x: torch.Tensor
    y: torch.Tensor
    uploaded: torch.cuda.Event
    consumed: torch.cuda.Event
    inferred: torch.cuda.Event
    downloaded: torch.cuda.Event


def build(logger):
    builder = trt.Builder(logger)
    network = builder.create_network()
    x = network.add_input("x", trt.float32, SHAPE)
    y = network.add_activation(x, trt.ActivationType.RELU).get_output(0)
    y.name = "y"
    network.mark_output(y)
    plan = builder.build_serialized_network(network, builder.create_builder_config())
    if plan is None:
        raise RuntimeError("TensorRT build failed")
    return plan


def execute(context, slot, stream):
    if not context.set_tensor_address("x", slot.x.data_ptr()) or not context.set_tensor_address("y", slot.y.data_ptr()):
        raise RuntimeError("Tensor address binding failed")
    if not context.set_input_consumed_event(slot.consumed.cuda_event):
        raise RuntimeError("Could not set input-consumed event")
    if not context.execute_async_v3(stream.cuda_stream):
        raise RuntimeError("TensorRT enqueue failed")


def run(engine, inputs, pipelined):
    upload = torch.cuda.Stream()
    compute = torch.cuda.Stream() if pipelined else upload
    download = torch.cuda.Stream() if pipelined else upload
    context = engine.create_execution_context()
    slots = [Slot(torch.empty(SHAPE, device="cuda"), torch.empty(SHAPE, device="cuda"),
                  *(torch.cuda.Event() for _ in range(4))) for _ in range(2)]
    outputs = [torch.empty_like(x, pin_memory=True) for x in inputs]
    # torch.cuda.Event lazily creates a CUDA handle on its first record.
    for slot in slots:
        slot.consumed.record(compute)
    compute.synchronize()
    origin = torch.cuda.Event(enable_timing=True)
    origin.record(upload)
    compute.wait_event(origin)
    download.wait_event(origin)
    intervals = {"HtoD": [], "compute": [], "DtoH": []}

    for i, (source, result) in enumerate(zip(inputs, outputs)):
        slot = slots[i % len(slots)]
        if i >= len(slots):
            upload.wait_event(slot.consumed)
        for name, stream in (("HtoD", upload), ("compute", compute), ("DtoH", download)):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            with torch.cuda.stream(stream):
                if name == "HtoD":
                    start.record(stream)
                    slot.x.copy_(source, non_blocking=True)
                    slot.uploaded.record(stream)
                elif name == "compute":
                    stream.wait_event(slot.uploaded)
                    if i >= len(slots):
                        stream.wait_event(slot.downloaded)
                    start.record(stream)
                    execute(context, slot, stream)
                    slot.inferred.record(stream)
                else:
                    stream.wait_event(slot.inferred)
                    start.record(stream)
                    result.copy_(slot.y, non_blocking=True)
                    slot.downloaded.record(stream)
                end.record(stream)
            intervals[name].append((start, end))
    download.synchronize()
    timeline = {name: [(origin.elapsed_time(start), origin.elapsed_time(end)) for start, end in events]
                for name, events in intervals.items()}
    overlap = sum(max(0, min(b, d) - max(a, c))
                  for a, b in timeline["compute"]
                  for direction in ("HtoD", "DtoH") for c, d in timeline[direction])
    elapsed = timeline["DtoH"][-1][1]
    print(f"pipelined={pipelined}, batch wall GPU time={elapsed:.3f} ms, "
          f"summed copy/compute intersection={overlap:.3f} ms")
    return outputs


@torch.inference_mode()
def main():
    torch.manual_seed(0)
    torch.set_num_threads(2)
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(build(logger))
    if engine is None:
        raise RuntimeError("Deserialization failed")
    inputs = [torch.empty(SHAPE, pin_memory=True).normal_() for _ in range(REQUESTS)]
    for results in (run(engine, inputs, False), run(engine, inputs, True)):
        for actual, source in zip(results, inputs):
            torch.testing.assert_close(actual, source.relu(), atol=0, rtol=0)
    print(f"All {REQUESTS} outputs match the eager baseline in both routes")


if __name__ == "__main__":
    main()
