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

from cuda.bindings import runtime as cuda
import tensorrt as trt
import torch
from tensorrt_cookbook import TRTWrapperV1

SHAPE = (16, 128)


def check(result):
    error, *values = result
    if error != cuda.cudaError_t.cudaSuccess:
        raise RuntimeError(f"CUDA failed: {error}")
    return values[0] if values else None


def build():
    tw = TRTWrapperV1(logger=trt.Logger.WARNING)
    x = tw.network.add_input("x", trt.float32, SHAPE)
    y = tw.network.add_activation(x, trt.ActivationType.RELU).get_output(0)
    y.name = "y"
    if not tw.build([y]):
        raise RuntimeError("Could not build graph test engine")
    return tw


@torch.inference_mode()
def main():
    torch.manual_seed(0)
    tw = build()
    runtime = trt.Runtime(tw.logger)
    engine = runtime.deserialize_cuda_engine(tw.engine_bytes)
    assert engine is not None
    context = engine.create_execution_context()
    stream = torch.cuda.Stream()
    handle = stream.cuda_stream
    d2d = cuda.cudaMemcpyKind.cudaMemcpyDeviceToDevice
    with torch.cuda.stream(stream), ExitStack() as cleanup:
        stage_in = torch.zeros(SHAPE, device="cuda")
        stage_out = torch.empty_like(stage_in)
        requests = [(torch.randn_like(stage_in), torch.empty_like(stage_out)) for _ in range(3)]
        nbytes = stage_in.nbytes
        assert context.set_tensor_address("x", stage_in.data_ptr())
        assert context.set_tensor_address("y", stage_out.data_ptr())
        assert context.execute_async_v3(handle)
        stream.synchronize()

        check(cuda.cudaStreamBeginCapture(handle, cuda.cudaStreamCaptureMode.cudaStreamCaptureModeThreadLocal))
        enqueued = context.execute_async_v3(handle)
        child = check(cuda.cudaStreamEndCapture(handle))
        cleanup.callback(cuda.cudaGraphDestroy, child)
        assert enqueued
        parent = check(cuda.cudaGraphCreate(0))
        cleanup.callback(cuda.cudaGraphDestroy, parent)
        x, y = requests[0]
        upload = check(cuda.cudaGraphAddMemcpyNode1D(parent, None, 0, stage_in.data_ptr(), x.data_ptr(), nbytes, d2d))
        compute = check(cuda.cudaGraphAddChildGraphNode(parent, [upload], 1, child))
        download = check(cuda.cudaGraphAddMemcpyNode1D(parent, [compute], 1, y.data_ptr(), stage_out.data_ptr(), nbytes, d2d))
        executable = check(cuda.cudaGraphInstantiate(parent, 0))
        cleanup.callback(cuda.cudaGraphExecDestroy, executable)

        for x, y in requests:
            check(cuda.cudaGraphExecMemcpyNodeSetParams1D(executable, upload, stage_in.data_ptr(), x.data_ptr(), nbytes, d2d))
            check(cuda.cudaGraphExecMemcpyNodeSetParams1D(executable, download, y.data_ptr(), stage_out.data_ptr(), nbytes, d2d))
            check(cuda.cudaGraphLaunch(executable, handle))
            stream.synchronize()
            torch.testing.assert_close(y, x.relu(), atol=0, rtol=0)
        print(f"{len(requests)} request buffer pairs verified with one graph executable")


if __name__ == "__main__":
    main()
