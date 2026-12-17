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

import ctypes
from collections import OrderedDict
from statistics import median
from time import perf_counter_ns

import numpy as np
import tensorrt as trt
import torch
from cuda.bindings import runtime as cudart
from tensorrt_cookbook import build_mnist_network_trt, case_mark, cookbook_path, load_mnist_network_trt, TRTWrapperV1

n_context = 2
n_test = 10
input_data_file = cookbook_path("00-Data", "data", "InferenceData.npy")
input_data = {"x": np.load(input_data_file)}

@case_mark
def case_normal(b_skip_memory_copy: bool = False):
    tw = TRTWrapperV1()
    load_mnist_network_trt(tw)
    tw.build()

    # Unpack tw.setup() and rewrite it here
    tw.runtime = trt.Runtime(tw.logger)
    tw.engine = tw.runtime.deserialize_cuda_engine(tw.engine_bytes)
    tw.tensor_name_list = [tw.engine.get_tensor_name(i) for i in range(tw.engine.num_io_tensors)]
    tw.n_input = sum([tw.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT for name in tw.tensor_name_list])
    tw.n_output = tw.engine.num_io_tensors - tw.n_input

    context_list = [tw.engine.create_execution_context() for _ in range(n_context)]
    buffer_list = [OrderedDict() for _ in range(n_context)]
    stream_list = [cudart.cudaStreamCreate()[1] for _ in range(n_context)]

    for context, buffer, stream in zip(context_list, buffer_list, stream_list):
        context.set_optimization_profile_async(0, stream)  # We only have 1 optimization-profile, i.e., 0
        for name, data in input_data.items():
            context.set_input_shape(name, data.shape)

        for name in tw.tensor_name_list:
            data_type = tw.engine.get_tensor_dtype(name)
            runtime_shape = context.get_tensor_shape(name)
            n_byte = trt.volume(runtime_shape) * data_type.itemsize
            pBuffer = cudart.cudaHostAlloc(n_byte, cudart.cudaHostAllocWriteCombined)[1]
            host_ptr = ctypes.cast(pBuffer, ctypes.POINTER(ctypes.c_ubyte * n_byte)).contents
            host_buffer = np.frombuffer(host_ptr, dtype=trt.nptype(data_type)).reshape(runtime_shape)
            device_buffer = cudart.cudaMallocAsync(n_byte, stream)[1]
            buffer[name] = [host_buffer, device_buffer, n_byte]

        for name, data in input_data.items():
            for i in range(data.size):
                buffer[name][0].reshape(-1)[i] = data.reshape(-1)[i]

        for name in tw.tensor_name_list:
            context.set_tensor_address(name, buffer[name][1])

    # Do many inference on each context
    for i in range(n_test):
        if not b_skip_memory_copy:
            cudart.cudaMemcpyAsync(buffer_list[0]["x"][1], buffer_list[0]["x"][0], buffer_list[0]["x"][2], cudart.cudaMemcpyKind.cudaMemcpyHostToDevice, stream_list[0])
            cudart.cudaMemcpyAsync(buffer_list[1]["x"][1], buffer_list[1]["x"][0], buffer_list[1]["x"][2], cudart.cudaMemcpyKind.cudaMemcpyHostToDevice, stream_list[1])

        context_list[0].execute_async_v3(stream_list[0])
        context_list[1].execute_async_v3(stream_list[1])

        if not b_skip_memory_copy:
            cudart.cudaMemcpyAsync(buffer_list[0]["y"][0], buffer_list[0]["y"][1], buffer_list[0]["y"][2], cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost, stream_list[0])
            cudart.cudaMemcpyAsync(buffer_list[1]["y"][0], buffer_list[1]["y"][1], buffer_list[1]["y"][2], cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost, stream_list[1])

    for stream in stream_list:
        cudart.cudaStreamSynchronize(stream)

    for buffer in buffer_list:
        cudart.cudaFree(buffer["x"][1])
        cudart.cudaFree(buffer["y"][1])


@case_mark
@torch.inference_mode()
def case_profile_switch_cost():
    tw = TRTWrapperV1(logger=trt.Logger.WARNING)
    outputs = build_mnist_network_trt(tw)
    extra = tw.builder.create_optimization_profile()
    extra.set_shape("x", (1, 1, 28, 28), (4, 1, 28, 28), (4, 1, 28, 28))
    if not tw.build(outputs, extra_profile_list=[extra]):
        raise RuntimeError("Could not build two-profile MNIST")
    runtime = trt.Runtime(tw.logger)
    engine = runtime.deserialize_cuda_engine(tw.engine_bytes)
    stream = torch.cuda.Stream()

    def prepare(context, profile, buffers):
        if context.active_optimization_profile != profile:
            assert context.set_optimization_profile_async(profile, stream.cuda_stream)
        assert context.set_input_shape("x", buffers["x"].shape)
        for name, tensor in buffers.items():
            assert context.set_tensor_address(name, tensor.data_ptr())

    with torch.cuda.stream(stream):
        image = torch.from_numpy(input_data["x"]).cuda()
        buffers = [{"x": image.repeat(batch, 1, 1, 1), "y": torch.empty((batch, 10), device="cuda"),
                    "z": torch.empty((batch, 1), device="cuda", dtype=torch.int32)} for batch in (1, 4)]
        start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))

        def measure(context):
            start.record(stream)
            begin = perf_counter_ns()
            if not context.execute_async_v3(stream.cuda_stream):
                raise RuntimeError("MNIST enqueue failed")
            host_us = (perf_counter_ns() - begin) / 1000
            stop.record(stream)
            stop.synchronize()
            return host_us, start.elapsed_time(stop) * 1000

        reference = []
        for route in ("stable", "shape only", "profile and shape", "prewarmed contexts"):
            prewarmed = route == "prewarmed contexts"
            contexts = [engine.create_execution_context() for _ in range(2 if prewarmed else 1)]
            for index, bindings in enumerate(buffers):
                context = contexts[index % len(contexts)]
                prepare(context, index if prewarmed or route == "profile and shape" else 0, bindings)
                for _ in range(5):
                    measure(context)
                if route == "stable":
                    reference.append(bindings["y"].clone())
            first, repeated = [], []
            for step in range(24):
                index = 1 if route == "stable" else step % 2
                context = contexts[index % len(contexts)]
                if route in ("shape only", "profile and shape"):
                    prepare(context, index if route == "profile and shape" else 0, buffers[index])
                first.append(measure(context))
                repeated.append(measure(context))
            for bindings, expected in zip(buffers, reference):
                torch.testing.assert_close(bindings["y"], expected, atol=1e-5, rtol=1e-4)
                torch.testing.assert_close(bindings["z"].flatten().long(), expected.argmax(1))
            first_host, first_gpu = map(median, zip(*first))
            repeated_host, repeated_gpu = map(median, zip(*repeated))
            print(f"MNIST {route}: first host/event={first_host:.2f}/{first_gpu:.2f} us, "
                  f"repeated={repeated_host:.2f}/{repeated_gpu:.2f} us")


if __name__ == "__main__":
    case_normal(False)
    case_normal(True)
    case_profile_switch_cost()

    print("Finish")
