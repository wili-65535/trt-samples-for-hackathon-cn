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

from ctypes import c_char_p, c_void_p, py_object, pythonapi

import nccl.core as nccl
import numpy as np
import tensorrt as trt
import torch
import torch.multiprocessing as mp
from tensorrt_cookbook import TRTWrapperV1

WORLD_SIZE = 2
BATCH, WIDTH, HIDDEN = 16, 64, 128


def make_weights():
    rng = np.random.default_rng(65)
    return tuple(rng.standard_normal(shape, dtype=np.float32) / 16
                 for shape in ((WIDTH, HIDDEN), (WIDTH, HIDDEN), (HIDDEN, WIDTH)))


def build_shard(rank, weights):
    gate, up, down = weights
    columns = slice(rank * HIDDEN // WORLD_SIZE, (rank + 1) * HIDDEN // WORLD_SIZE)
    shard = tuple(np.ascontiguousarray(w) for w in (gate[:, columns], up[:, columns], down[columns, :]))
    wrapper = TRTWrapperV1()
    wrapper.builder_config.clear_flag(trt.BuilderFlag.TF32)
    net = wrapper.network
    x = net.add_input("input", trt.float32, (BATCH, WIDTH))

    def project(tensor, weight):
        constant = net.add_constant(weight.shape, weight).get_output(0)
        return net.add_matrix_multiply(tensor, trt.MatrixOperation.NONE, constant, trt.MatrixOperation.NONE).get_output(0)

    g = project(x, shard[0])
    sigmoid = net.add_activation(g, trt.ActivationType.SIGMOID).get_output(0)
    silu = net.add_elementwise(g, sigmoid, trt.ElementWiseOperation.PROD).get_output(0)
    product = net.add_elementwise(silu, project(x, shard[1]), trt.ElementWiseOperation.PROD).get_output(0)
    partial = project(product, shard[2])
    collective = net.add_dist_collective(partial, trt.CollectiveOperation.ALL_REDUCE, trt.ReduceOperation.SUM, -1, [0, 1])
    collective.num_ranks = WORLD_SIZE
    output = collective.get_output(0)
    output.name = "output"
    assert wrapper.build([output])
    shard_bytes = sum(w.nbytes for w in shard)
    assert shard_bytes * WORLD_SIZE == sum(w.nbytes for w in weights)
    return wrapper, shard_bytes


def communicator_capsule(communicator):
    # TensorRT borrows the ncclComm_t, so keep the communicator alive through execution.
    make_capsule = pythonapi.PyCapsule_New
    make_capsule.restype = py_object
    make_capsule.argtypes = [c_void_p, c_char_p, c_void_p]
    return make_capsule(c_void_p(int(communicator.ptr)), b"ncclComm_t", None)


def run_rank(rank, unique_id, capture):
    torch.cuda.set_device(rank)
    weights = make_weights()
    wrapper, shard_bytes = build_shard(rank, weights)
    runtime = trt.Runtime(wrapper.logger)
    engine = runtime.deserialize_cuda_engine(wrapper.engine_bytes)
    assert engine is not None
    context = engine.create_execution_context()
    assert context is not None
    communicator = nccl.Communicator.init(nranks=WORLD_SIZE, rank=rank, unique_id=nccl.UniqueId.from_bytes(unique_id))
    assert context.set_communicator(communicator_capsule(communicator))
    stream = torch.cuda.Stream()
    x = torch.empty((BATCH, WIDTH), device=rank)
    y = torch.empty_like(x)
    assert context.set_tensor_address("input", x.data_ptr())
    assert context.set_tensor_address("output", y.data_ptr())

    def enqueue():
        assert context.execute_async_v3(stream.cuda_stream)

    gate, up, down = (torch.from_numpy(w) for w in weights)
    inputs = [torch.randn(BATCH, WIDTH, generator=torch.Generator().manual_seed(650 + i)) for i in range(3)]

    def verify(index, submit):
        host = inputs[index]
        expected = (torch.nn.functional.silu(host @ gate) * (host @ up)) @ down
        with torch.cuda.stream(stream):
            x.copy_(host)
            submit()
        stream.synchronize()
        torch.testing.assert_close(y.cpu(), expected, rtol=2e-5, atol=1e-6)
        return y.cpu()

    try:
        baseline = [verify(index, enqueue) for index in range(len(inputs))]
        print(f"rank {rank} GPU {rank}: {shard_bytes} B local weights, {y.nbytes} B AllReduce payload, 3 inputs verified", flush=True)
        if capture:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
                enqueue()
            for index, expected in enumerate(baseline):
                torch.testing.assert_close(verify(index, graph.replay), expected, rtol=0, atol=0)

            print(f"rank {rank}: 3 graph replays matched ordinary enqueue", flush=True)
            graph.reset()
    finally:
        stream.synchronize()
        del context
        communicator.destroy()


def run_mlp(capture):
    mp.spawn(run_rank, args=(nccl.get_unique_id().as_bytes, capture), nprocs=WORLD_SIZE, join=True)
