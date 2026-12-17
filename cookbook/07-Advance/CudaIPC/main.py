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

import ctypes
import multiprocessing as mp

from cuda.bindings import runtime as cudart
import numpy as np


COUNT = 256
NBYTES = COUNT * np.dtype(np.float32).itemsize
HANDLE_BYTES = 64
FLAGS = cudart.cudaEventInterprocess | cudart.cudaEventDisableTiming


class CudaError(RuntimeError):
    def __init__(self, status):
        super().__init__(f"CUDA runtime: {status}")
        self.status = status


def cuda(result):
    status, *values = result
    if status != cudart.cudaError_t.cudaSuccess:
        raise CudaError(status)
    if len(values) == 1:
        return values[0]


def pack(handle):
    return ctypes.string_at(handle.getPtr(), HANDLE_BYTES)


def unpack(kind, payload):
    assert len(payload) == HANDLE_BYTES
    handle = kind()
    ctypes.memmove(handle.getPtr(), payload, HANDLE_BYTES)
    return handle


def open_event(payload):
    return cuda(cudart.cudaIpcOpenEventHandle(unpack(cudart.cudaIpcEventHandle_t, payload)))


def copy(destination, source, kind, stream):
    cuda(cudart.cudaMemcpyAsync(destination, source, NBYTES, kind, stream))


def worker(channel):
    with channel:
        memory, ready_payload = channel.recv()
        ready = open_event(ready_payload)
        done = cuda(cudart.cudaEventCreateWithFlags(FLAGS))
        stream = cuda(cudart.cudaStreamCreate())
        ptr = None
        try:
            handle = unpack(cudart.cudaIpcMemHandle_t, memory)
            ptr = cuda(cudart.cudaIpcOpenMemHandle(handle, 1))  # cudaIpcMemLazyEnablePeerAccess
            cuda(cudart.cudaStreamWaitEvent(stream, ready, 0))
            copy(ptr + NBYTES, ptr, cudart.cudaMemcpyKind.cudaMemcpyDeviceToDevice, stream)
            cuda(cudart.cudaEventRecord(done, stream))
            channel.send(pack(cuda(cudart.cudaIpcGetEventHandle(done))))
            assert channel.recv() == "copied"
        finally:
            cuda(cudart.cudaStreamSynchronize(stream))
            if ptr is not None:
                cuda(cudart.cudaIpcCloseMemHandle(ptr))
            cuda(cudart.cudaStreamDestroy(stream))
            cuda(cudart.cudaEventDestroy(done))
            cuda(cudart.cudaEventDestroy(ready))


def main():
    stream = cuda(cudart.cudaStreamCreate())
    ptr = ready = host = None
    try:
        try:
            ptr = cuda(cudart.cudaMalloc(2 * NBYTES))
            ready = cuda(cudart.cudaEventCreateWithFlags(FLAGS))
            memory = pack(cuda(cudart.cudaIpcGetMemHandle(ptr)))
            ready_payload = pack(cuda(cudart.cudaIpcGetEventHandle(ready)))
        except CudaError as error:
            if error.status == cudart.cudaError_t.cudaErrorNotSupported:
                print(f"SKIP: CUDA IPC unavailable: {error}")
                return
            raise

        host = cuda(cudart.cudaMallocHost(2 * NBYTES))
        host_bytes = (ctypes.c_float * (2 * COUNT)).from_address(host)
        data, output = np.ctypeslib.as_array(host_bytes).reshape(2, COUNT)
        data[:] = np.arange(COUNT, dtype=np.float32)
        copy(ptr, host, cudart.cudaMemcpyKind.cudaMemcpyHostToDevice, stream)
        cuda(cudart.cudaEventRecord(ready, stream))

        spawn = mp.get_context("spawn")
        parent, child = spawn.Pipe()
        process = spawn.Process(target=worker, args=(child,))
        process.start()
        child.close()
        try:
            with parent:
                parent.send((memory, ready_payload))
                if not parent.poll(15):
                    raise TimeoutError("CUDA IPC worker did not return its event")
                done = open_event(parent.recv())
                try:
                    cuda(cudart.cudaStreamWaitEvent(stream, done, 0))
                    copy(host + NBYTES, ptr + NBYTES, cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost, stream)
                    cuda(cudart.cudaStreamSynchronize(stream))
                finally:
                    cuda(cudart.cudaEventDestroy(done))
                parent.send("copied")
            process.join(timeout=15)
            assert process.exitcode == 0
        finally:
            if process.is_alive():
                process.terminate()
                process.join()
        np.testing.assert_array_equal(output, data)
        print(f"CUDA IPC: worker copied {NBYTES} B device-to-device; parent verified the result")
    finally:
        cuda(cudart.cudaStreamSynchronize(stream))
        if ready is not None:
            cuda(cudart.cudaEventDestroy(ready))
        if ptr is not None:
            cuda(cudart.cudaFree(ptr))
        if host is not None:
            cuda(cudart.cudaFreeHost(host))
        cuda(cudart.cudaStreamDestroy(stream))


if __name__ == "__main__":
    main()
