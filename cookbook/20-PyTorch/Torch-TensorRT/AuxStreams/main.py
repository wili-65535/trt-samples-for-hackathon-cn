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

import sys
from pathlib import Path

import tensorrt as trt
import torch
import torch_tensorrt
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from MultiStream.main import benchmark
from utils import print_environment, reset_output_directory, time_block

BATCH_SIZES = (16, 1024)
WIDTH = 512
DTYPE = torch.float16

class Branch(nn.Module):

    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(WIDTH, WIDTH, bias=False) for _ in range(4))

    def forward(self, x):
        for layer in self.layers:
            x = torch.addmm(x, x, layer.weight.t())
        return x

class ForkJoin(nn.Module):

    def __init__(self):
        super().__init__()
        self.left = Branch()
        self.right = Branch()

    def forward(self, x):
        return torch.cat((self.left(x), self.right(x)), dim=-1)

def make_workload(batch):
    torch.manual_seed(0)
    baseline = ForkJoin().eval().to(device="cuda", dtype=DTYPE)
    inputs = [torch.randn(batch, WIDTH, device="cuda", dtype=DTYPE) for _ in range(2)]
    return baseline, inputs

class Engine:

    def __init__(self, runtime, serialized_engine, example):
        self.engine = runtime.deserialize_cuda_engine(serialized_engine)
        if self.engine is None:
            raise RuntimeError("TensorRT failed to deserialize the engine")
        names = [self.engine.get_tensor_name(index) for index in range(self.engine.num_io_tensors)]
        self.input_name, = [name for name in names if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT]
        self.output_name, = [name for name in names if self.engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT]
        assert self.engine.get_tensor_dtype(self.output_name) == trt.DataType.HALF
        self.output = torch.empty(tuple(self.engine.get_tensor_shape(self.output_name)), dtype=example.dtype, device=example.device)
        self.context = self.engine.create_execution_context()
        if self.context is None or not self.context.set_tensor_address(self.output_name, self.output.data_ptr()):
            raise RuntimeError("TensorRT failed to bind the output buffer")

    def __call__(self, x):
        if not self.context.set_tensor_address(self.input_name, x.data_ptr()):
            raise RuntimeError("TensorRT failed to bind the input buffer")
        if not self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("TensorRT enqueue failed")
        return self.output

@torch.inference_mode()
def main():
    print_environment()
    print(f"Torch-TensorRT {torch_tensorrt.__version__}, TensorRT {trt.__version__}")
    logger = trt.Logger(trt.Logger.ERROR)
    runtime = trt.Runtime(logger)
    directory = reset_output_directory(Path(__file__).resolve().parent / "output")
    for batch in BATCH_SIZES:
        print(f"\nBatch {batch}, width {WIDTH}, {DTYPE}, four residual GEMMs per branch", flush=True)
        model, inputs = make_workload(batch)
        exported = torch.export.export(model, (inputs[0], ), strict=True)
        variants = {}
        for limit in (0, 2):
            label = f"Torch-TensorRT max_aux_streams={limit}"
            with time_block(f"Build {label}"):
                serialized = torch_tensorrt.dynamo.convert_exported_program_to_serialized_trt_engine(
                    exported,
                    arg_inputs=[inputs[0]],
                    max_aux_streams=limit,
                    require_full_compilation=True,
                    min_block_size=1,
                    timing_cache_path=str(directory / f"timing-{batch}-{limit}.bin"),
                )
            run = Engine(runtime, serialized, inputs[0])
            actual = run.engine.num_aux_streams
            assert 0 <= actual <= limit
            print(f"{label}: actual_aux_streams={actual}, context_device_memory={run.engine.device_memory_size_v2} bytes")
            variants[label] = run
        # TensorRT may fuse the residual add into the GEMM epilogue and round FP16 differently.
        benchmark(model, inputs, variants, "Torch-TensorRT max_aux_streams=0", atol=1e-2)
    print("Finish")

if __name__ == "__main__":
    main()
