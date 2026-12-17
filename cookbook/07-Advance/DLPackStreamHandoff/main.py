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

from importlib.util import find_spec
from pathlib import Path
import sys

import tensorrt as trt
import torch
from tensorrt_cookbook import TRTWrapperV1


DEPS = Path(__file__).resolve().parent / "output" / "deps"


def main():
    if DEPS.is_dir():
        sys.path.insert(0, str(DEPS))
    if find_spec("cupy") is None:
        print("SKIP: install CuPy built for the active CUDA major version (see README.md)")
        return
    import cupy as cp

    wrapper = TRTWrapperV1(logger=trt.Logger.WARNING)
    source = wrapper.network.add_input("x", trt.float32, (256,))
    output = wrapper.network.add_unary(source, trt.UnaryOperation.NEG).get_output(0)
    output.name = "y"
    assert wrapper.build([output])
    runtime = trt.Runtime(wrapper.logger)
    engine = runtime.deserialize_cuda_engine(wrapper.engine_bytes)
    assert engine is not None
    context = engine.create_execution_context()
    assert context is not None

    producer, final_stream = torch.cuda.Stream(), torch.cuda.Stream()
    cupy_stream = cp.cuda.Stream(non_blocking=True)
    with torch.cuda.stream(producer):
        x = torch.arange(256, dtype=torch.float32, device="cuda") * 2
    with cupy_stream:
        # CuPy passes its stream to Tensor.__dlpack__ so the exported storage is safe to read.
        view = cp.from_dlpack(x)
        assert view.data.ptr == x.data_ptr()
        intermediate = view + cp.float32(3)
        result = cp.empty_like(intermediate)
        assert context.set_tensor_address("x", intermediate.data.ptr)
        assert context.set_tensor_address("y", result.data.ptr)
        assert context.execute_async_v3(cupy_stream.ptr)
        ready = cupy_stream.record()

    with torch.cuda.stream(final_stream):
        # Wait for the raw TensorRT enqueue and its writes to the CuPy allocation.
        cp.cuda.runtime.streamWaitEvent(final_stream.cuda_stream, ready.ptr, 0)
        imported = torch.from_dlpack(result)
        assert imported.data_ptr() == result.data.ptr
        final = imported * 2
    final_stream.synchronize()
    expected = -(torch.arange(256, dtype=torch.float32) * 2 + 3) * 2
    torch.testing.assert_close(final.cpu(), expected, rtol=0, atol=0)
    print("PyTorch → CuPy/DLPack → TensorRT → PyTorch verified on three non-default streams")
    print("Both DLPack imports reused their producer device addresses")


if __name__ == "__main__":
    main()
