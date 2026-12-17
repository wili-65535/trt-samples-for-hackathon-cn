# Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES.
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

from cuda.bindings import runtime as cudart
import tensorrt as trt
import torch
from tensorrt_cookbook import TRTWrapperV1


def build_negation(logger):
    wrapper = TRTWrapperV1(logger=logger)
    x = wrapper.network.add_input("x", trt.float32, (256,))
    y = wrapper.network.add_unary(x, trt.UnaryOperation.NEG).get_output(0)
    y.name = "y"
    assert wrapper.build([y])
    return bytes(wrapper.engine_bytes)


def enqueue(context, stream, x, y):
    assert context.set_tensor_address("x", x.data_ptr())
    assert context.set_tensor_address("y", y.data_ptr())
    assert context.execute_async_v3(stream.cuda_stream)


def cuda(result):
    status, *_ = result
    if status != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(f"CUDA runtime: {status}")


def run_buffer_transfer():
    logger = trt.Logger(trt.Logger.WARNING)
    target = min(1, torch.cuda.device_count() - 1)
    with torch.cuda.device(0):
        plan = build_negation(logger)
        source_runtime = trt.Runtime(logger)
        source_engine = source_runtime.deserialize_cuda_engine(plan)
        producer = source_engine.create_execution_context()
        producing = torch.cuda.Stream()
        with torch.cuda.stream(producing):
            x = torch.arange(256, dtype=torch.float32, device="cuda")
            outgoing = torch.empty_like(x)
            enqueue(producer, producing, x, outgoing)
            ready = producing.record_event()

    routes = ["pinned"]
    with torch.cuda.device(target):
        target_runtime = trt.Runtime(logger)
        target_engine = target_runtime.deserialize_cuda_engine(plan)
        consumer = target_engine.create_execution_context()
        consuming = torch.cuda.Stream()
        enabled_peer = False
        if target == 0:
            routes.insert(0, "local")
        else:
            peer_supported = torch.cuda.can_device_access_peer(target, 0)
            print(f"GPU {target} can access GPU 0 via P2P: {peer_supported}")
            if peer_supported:
                result = cudart.cudaDeviceEnablePeerAccess(0, 0)
                if result[0] != cudart.cudaError_t.cudaErrorPeerAccessAlreadyEnabled:
                    cuda(result)
                    enabled_peer = True
                routes.insert(0, "peer")

        try:
            for route in routes:
                copy_ready = ready
                if route == "pinned":
                    staging = torch.empty_like(outgoing, device="cpu", pin_memory=True)
                    with torch.cuda.stream(producing):
                        staging.copy_(outgoing, non_blocking=True)
                        copy_ready = producing.record_event()
                with torch.cuda.stream(consuming):
                    consuming.wait_event(copy_ready)
                    incoming = torch.empty_like(outgoing, device=consuming.device)
                    if route == "peer":
                        cuda(cudart.cudaMemcpyPeerAsync(incoming.data_ptr(), target, outgoing.data_ptr(), 0,
                                                       incoming.nbytes, consuming.cuda_stream))
                    else:
                        incoming.copy_(staging if route == "pinned" else outgoing, non_blocking=True)
                    result = torch.empty_like(incoming)
                    enqueue(consumer, consuming, incoming, result)
                consuming.synchronize()
                torch.testing.assert_close(result.cpu(), torch.arange(256, dtype=torch.float32), atol=0, rtol=0)
                print(f"{route} GPU 0 → GPU {target}: {incoming.nbytes} B transferred between two engines and verified")
        finally:
            producing.synchronize()
            consuming.synchronize()
            if enabled_peer:
                cuda(cudart.cudaDeviceDisablePeerAccess(0))
            del consumer, target_engine, target_runtime
    with torch.cuda.device(0):
        del producer, source_engine, source_runtime
