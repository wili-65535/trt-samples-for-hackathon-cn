# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import numpy as np
import tensorrt as trt
import torch
from tensorrt_cookbook import TRTWrapperV1

MAX_BATCH, MAX_WAIT_MS, WIDTH = 4, 3, 16


@dataclass(frozen=True)
class Request:
    index: int
    arrival_ms: int
    image: np.ndarray


def batches(requests):
    # Arrivals are provided in timestamp order. At the deadline, flush before accepting later work.
    queue = []
    for request in requests:
        if queue and request.arrival_ms > queue[0].arrival_ms + MAX_WAIT_MS:
            yield queue[0].arrival_ms + MAX_WAIT_MS, queue, "deadline"
            queue = []
        queue.append(request)
        if len(queue) == MAX_BATCH:
            yield request.arrival_ms, queue, "size"
            queue = []
    if queue:
        yield queue[0].arrival_ms + MAX_WAIT_MS, queue, "deadline"


def build(weights):
    wrapper = TRTWrapperV1(logger=trt.Logger.ERROR)
    net = wrapper.network
    x = net.add_input("x", trt.float32, (-1, WIDTH))
    w = net.add_constant(weights.shape, weights).get_output(0)
    projected = net.add_matrix_multiply(x, trt.MatrixOperation.NONE, w, trt.MatrixOperation.NONE).get_output(0)
    output = net.add_activation(projected, trt.ActivationType.RELU).get_output(0)
    output.name = "y"
    wrapper.profile.set_shape("x", (1, WIDTH), (2, WIDTH), (MAX_BATCH, WIDTH))
    assert wrapper.build([output])
    wrapper.runtime = trt.Runtime(wrapper.logger)
    wrapper.engine = wrapper.runtime.deserialize_cuda_engine(wrapper.engine_bytes)
    assert wrapper.engine is not None
    wrapper.context = wrapper.engine.create_execution_context()
    assert wrapper.context is not None
    return wrapper


def run(wrapper, jobs):
    outputs, waits, triggers = {}, [], []
    x = torch.empty((MAX_BATCH, WIDTH), device="cuda")
    y = torch.empty((MAX_BATCH, 5), device="cuda")
    stream = torch.cuda.Stream()
    assert wrapper.context.set_tensor_address("x", x.data_ptr())
    assert wrapper.context.set_tensor_address("y", y.data_ptr())
    for dispatch_ms, requests, trigger in jobs:
        batch = len(requests)
        data = torch.from_numpy(np.stack([request.image for request in requests]))
        assert wrapper.context.set_input_shape("x", (batch, WIDTH))
        with torch.cuda.stream(stream):
            x[:batch].copy_(data)
            assert wrapper.context.execute_async_v3(stream.cuda_stream)
            predictions = y[:batch].cpu().numpy()
        for request, prediction in zip(requests, predictions, strict=True):
            assert request.index not in outputs
            outputs[request.index] = prediction
            wait = dispatch_ms - request.arrival_ms
            assert 0 <= wait <= MAX_WAIT_MS
            waits.append(wait)
        triggers.append(trigger)
        print(f"{trigger} at {dispatch_ms} ms: request IDs {[request.index for request in requests]}")
    return outputs, waits, triggers


def main():
    visits = (0, 0, 1, 2, 9, 11, 12, 19, 19, 20, 21, 27)
    requests = [Request(index, arrival, (np.arange(WIDTH, dtype=np.float32) + index) % 13 - 6)
                for index, arrival in enumerate(visits)]
    rng = np.random.default_rng(79)
    weights = rng.integers(-3, 4, (WIDTH, 5)).astype(np.float32)
    wrapper = build(weights)
    actual, waiting, triggers = run(wrapper, batches(requests))
    assert list(actual) == [request.index for request in requests]
    assert triggers == ["size", "deadline", "size", "deadline"], triggers
    for request in requests:
        expected = np.maximum(request.image @ weights, 0)
        np.testing.assert_array_equal(actual[request.index], expected)
    print(f"{len(requests)} requests in {len(triggers)} enqueues, "
          f"maximum simulated queue delay {max(waiting)} ms")


if __name__ == "__main__":
    main()
