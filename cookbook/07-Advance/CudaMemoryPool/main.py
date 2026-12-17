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

from contextlib import ExitStack
from ctypes import string_at

from cuda.bindings import runtime as cuda

REQUEST_SIZES = (128, 768, 256, 512, 128, 768)


def checked(result):
    status, *values = result
    if status != cuda.cudaError_t.cudaSuccess:
        raise RuntimeError(status.name)
    return values[0] if values else None


def run(pool=None):
    with ExitStack() as resources:
        producer = checked(cuda.cudaStreamCreate())
        resources.callback(lambda: checked(cuda.cudaStreamDestroy(producer)))
        consumer = checked(cuda.cudaStreamCreate())
        resources.callback(lambda: checked(cuda.cudaStreamDestroy(consumer)))
        events = []
        for _ in REQUEST_SIZES:
            pair = [checked(cuda.cudaEventCreateWithFlags(cuda.cudaEventDisableTiming)) for _ in range(2)]
            events.append(pair)
            for event in pair:
                resources.callback(lambda event=event: checked(cuda.cudaEventDestroy(event)))

        live, results = [], []
        try:
            for index, size in enumerate(REQUEST_SIZES):
                host = checked(cuda.cudaMallocHost(size))
                resources.callback(lambda host=host: checked(cuda.cudaFreeHost(host)))
                if pool is None:
                    device = checked(cuda.cudaMalloc(size))
                else:
                    device = checked(cuda.cudaMallocFromPoolAsync(size, pool, producer))
                live.append(device)
                value = index + 1
                ready, consumed = events[index]
                checked(cuda.cudaMemsetAsync(device, value, size, producer))
                checked(cuda.cudaEventRecord(ready, producer))
                checked(cuda.cudaStreamWaitEvent(consumer, ready, 0))
                checked(cuda.cudaMemcpyAsync(host, device, size, cuda.cudaMemcpyKind.cudaMemcpyDeviceToHost, consumer))
                if pool is not None:
                    # Put the free on the allocation stream, after the other stream has read the buffer.
                    checked(cuda.cudaEventRecord(consumed, consumer))
                    checked(cuda.cudaStreamWaitEvent(producer, consumed, 0))
                    checked(cuda.cudaFreeAsync(device, producer))
                    live.remove(device)
                results.append((host, size, value))
        finally:
            checked(cuda.cudaStreamSynchronize(consumer))
            checked(cuda.cudaStreamSynchronize(producer))
            for device in live:
                checked(cuda.cudaFree(device))

        for host, size, value in results:
            assert string_at(int(host), size) == bytes([value]) * size
        print(f"{'pool' if pool is not None else 'cudaMalloc'}: {len(results)} cross-stream readbacks verified")


def main():
    device = checked(cuda.cudaGetDevice())
    attr = cuda.cudaDeviceAttr.cudaDevAttrMemoryPoolsSupported
    if not checked(cuda.cudaDeviceGetAttribute(attr, device)):
        print("Skip: CUDA memory pools are unavailable")
        return

    run()
    props = cuda.cudaMemPoolProps()
    props.allocType = cuda.cudaMemAllocationType.cudaMemAllocationTypePinned
    props.location.type = cuda.cudaMemLocationType.cudaMemLocationTypeDevice
    props.location.id = device
    pool = checked(cuda.cudaMemPoolCreate(props))
    try:
        run(pool)
        attrs = cuda.cudaMemPoolAttr
        used = int(checked(cuda.cudaMemPoolGetAttribute(pool, attrs.cudaMemPoolAttrUsedMemCurrent)))
        peak = int(checked(cuda.cudaMemPoolGetAttribute(pool, attrs.cudaMemPoolAttrUsedMemHigh)))
        assert used == 0 and peak > 0
        checked(cuda.cudaMemPoolTrimTo(pool, 0))
        reserved = int(checked(cuda.cudaMemPoolGetAttribute(pool, attrs.cudaMemPoolAttrReservedMemCurrent)))
        print(f"Pool: peak used {peak} B, current used {used} B, reserved after trim {reserved} B")
    finally:
        checked(cuda.cudaMemPoolDestroy(pool))


if __name__ == "__main__":
    main()
