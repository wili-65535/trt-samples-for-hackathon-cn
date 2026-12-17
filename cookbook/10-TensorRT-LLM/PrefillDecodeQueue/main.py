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
from dataclasses import dataclass
from time import perf_counter

from cuda.bindings import runtime as cudart
import tensorrt as trt
import torch
from tensorrt_cookbook import TRTWrapperV1

PAGES, WIDTH, STEPS, REQUESTS = 8, 16, 4, 7


def cuda_check(result):
    if result[0] != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(f"CUDA runtime: {result[0].name}")


def build_stage(prefill):
    wrapper = TRTWrapperV1()
    net = wrapper.network
    if prefill:
        hidden = net.add_input("hidden", trt.float32, (2, PAGES, WIDTH))
        output = net.add_unary(hidden, trt.UnaryOperation.NEG).get_output(0)
        output.name = "kv"
    else:
        kv = net.add_input("kv", trt.float32, (2, PAGES, WIDTH))
        order = net.add_input("order", trt.int32, (1,))
        page = net.add_gather(kv, order, 1).get_output(0)
        total = net.add_reduce(page, trt.ReduceOperation.SUM, (1 << 0) | (1 << 2), False).get_output(0)
        output = net.add_cast(total, trt.int32).get_output(0)
        output.name = "token"
    assert wrapper.build([output])
    wrapper.runtime = trt.Runtime(wrapper.logger)
    wrapper.engine = wrapper.runtime.deserialize_cuda_engine(wrapper.engine_bytes)
    assert wrapper.engine is not None
    wrapper.context = wrapper.engine.create_execution_context()
    assert wrapper.context is not None
    return wrapper


def enqueue(context, stream, **tensors):
    for name, tensor in tensors.items():
        assert context.set_tensor_address(name, tensor.data_ptr())
    assert context.execute_async_v3(stream.cuda_stream)


@dataclass
class Slot:
    source_kv: torch.Tensor
    source_order: torch.Tensor
    decode_kv: torch.Tensor
    decode_order: torch.Tensor
    staged_kv: torch.Tensor
    staged_order: torch.Tensor


def allocate_slot():
    kv = torch.empty((2, PAGES, WIDTH), device="cuda:0")
    order = torch.empty(STEPS, dtype=torch.int32, device="cuda:0")
    return Slot(kv, order, torch.empty_like(kv, device="cuda:1"), torch.empty_like(order, device="cuda:1"),
                torch.empty_like(kv, device="cpu", pin_memory=True), torch.empty_like(order, device="cpu", pin_memory=True))


def simulate(prefill, decode, requests, capacity, route):
    produce = torch.cuda.Stream(device=0)
    transfer = torch.cuda.Stream(device=1)
    consume = torch.cuda.Stream(device=1)
    slots = [allocate_slot() for _ in range(capacity)]
    free = deque(range(capacity))
    pending = deque()
    completed = []
    first_token_ms = []
    backpressure = 0
    start = perf_counter()

    def finish_oldest():
        request_id, slot_id, submitted, first, done, tokens, received = pending.popleft()
        first.synchronize()
        first_token_ms.append((perf_counter() - submitted) * 1e3)
        done.synchronize()
        completed.append((request_id, tokens, received))
        free.append(slot_id)

    for request_id, (hidden, order) in enumerate(requests):
        if not free:
            backpressure += 1
            finish_oldest()
        submitted = perf_counter()
        slot_id = free.popleft()
        slot = slots[slot_id]
        tokens = torch.empty(STEPS, dtype=torch.int32, device="cuda:1")
        received = torch.empty_like(slot.decode_order)

        with torch.cuda.stream(produce):
            enqueue(prefill.context, produce, hidden=hidden, kv=slot.source_kv)
            slot.source_order.copy_(order)
            if route == "pinned":
                slot.staged_kv.copy_(slot.source_kv, non_blocking=True)
                slot.staged_order.copy_(slot.source_order, non_blocking=True)
            ready = produce.record_event()

        with torch.cuda.stream(transfer):
            transfer.wait_event(ready)
            if route == "peer":
                for dest, source in ((slot.decode_kv, slot.source_kv), (slot.decode_order, slot.source_order)):
                    cuda_check(cudart.cudaMemcpyPeerAsync(dest.data_ptr(), 1, source.data_ptr(), 0, source.nbytes, transfer.cuda_stream))
            else:
                slot.decode_kv.copy_(slot.staged_kv, non_blocking=True)
                slot.decode_order.copy_(slot.staged_order, non_blocking=True)
            delivered = transfer.record_event()

        with torch.cuda.stream(consume):
            consume.wait_event(delivered)
            received.copy_(slot.decode_order)
            for step in range(STEPS):
                enqueue(decode.context, consume, kv=slot.decode_kv, order=slot.decode_order[step:step + 1], token=tokens[step:step + 1])
                if step == 0:
                    first = consume.record_event()
            done = consume.record_event()
        pending.append((request_id, slot_id, submitted, first, done, tokens, received))

    while pending:
        finish_oldest()
    elapsed = perf_counter() - start
    assert backpressure == len(requests) - capacity
    print(f"{route}, queue={capacity}: {len(completed)} requests, backpressure={backpressure}, "
          f"{len(completed) / elapsed:.0f} requests/s, mean host-observed first-token {sum(first_token_ms) / len(first_token_ms):.3f} ms")
    return [(request_id, tokens.cpu(), order.cpu()) for request_id, tokens, order in completed]


def main():
    if torch.cuda.device_count() < 2:
        print("Skip: two visible CUDA devices are required")
        return

    pages = torch.arange(2 * PAGES * WIDTH, dtype=torch.float32).reshape(2, PAGES, WIDTH)
    host = [(pages + index * 17, torch.tensor([(index + step * 3) % PAGES for step in range(STEPS)], dtype=torch.int32))
            for index in range(REQUESTS)]
    expected = [(index, -hidden[:, order.long(), :].sum(dim=(0, 2)).int(), order) for index, (hidden, order) in enumerate(host)]
    with torch.cuda.device(0):
        prefill = build_stage(True)
        requests = [(hidden.cuda(), order.cuda()) for hidden, order in host]
        torch.cuda.synchronize()
    with torch.cuda.device(1):
        decode = build_stage(False)

    def check(route):
        for capacity in (1, 2):
            actual = simulate(prefill, decode, requests, capacity, route)
            for (request_id, tokens, pages), (reference_id, reference_tokens, reference_pages) in zip(actual, expected, strict=True):
                assert request_id == reference_id
                torch.testing.assert_close(tokens, reference_tokens, atol=0, rtol=0)
                torch.testing.assert_close(pages, reference_pages, atol=0, rtol=0)
            print(f"{route}, queue={capacity}: request IDs, 28 tokens and page order match")

    try:
        check("pinned")
        if torch.cuda.can_device_access_peer(1, 0):
            with torch.cuda.device(1):
                status = cudart.cudaDeviceEnablePeerAccess(0, 0)
                enabled_here = status[0] != cudart.cudaError_t.cudaErrorPeerAccessAlreadyEnabled
                if enabled_here:
                    cuda_check(status)
            try:
                check("peer")
            finally:
                with torch.cuda.device(1):
                    torch.cuda.synchronize()
                    if enabled_here:
                        cuda_check(cudart.cudaDeviceDisablePeerAccess(0))
        else:
            print("P2P unavailable; pinned route verified")
    finally:
        with torch.cuda.device(1):
            torch.cuda.synchronize()
            del decode
        with torch.cuda.device(0):
            torch.cuda.synchronize()
            del prefill
    print("Finish")


if __name__ == "__main__":
    main()
