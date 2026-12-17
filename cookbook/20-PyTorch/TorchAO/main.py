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

import os
import sys
from copy import deepcopy
from multiprocessing import get_context
from pathlib import Path

import torch
from torch import nn
from torchao import quantization

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import compiler_cache_environment, print_environment, reset_output_directory, set_fp32_precision, time_block

WIDTH = 4096
BATCH = 16
REPEATS = 30

def benchmark(name, model, x, *, autocast_dtype=None):
    with torch.autocast("cuda", dtype=autocast_dtype, enabled=autocast_dtype is not None):
        for _ in range(5):
            model(x)
        torch.cuda.synchronize()
        with time_block(f"{name}, {REPEATS} calls"):
            for _ in range(REPEATS):
                output = model(x)
            torch.cuda.synchronize()
    return output

def verify_output(name, output, expected, tolerance):
    expected = expected.float()
    relative_l2 = ((output.float() - expected).norm() / expected.norm()).item()
    assert relative_l2 < tolerance, (name, relative_l2, tolerance)
    print(f"{name}: output dtype={output.dtype}, relative L2 error={relative_l2:.4f}, parity=PASS")

def benchmark_quantized(name, config, dense, dense_bytes, inputs, expected, tolerance):
    before = torch.cuda.memory_allocated()
    quantized = deepcopy(dense)
    quantization.quantize_(quantized, config)
    quantized_bytes = torch.cuda.memory_allocated() - before
    assert 0 < quantized_bytes < dense_bytes, (name, quantized_bytes, dense_bytes)
    print(f"{name}: live parameter allocation={quantized_bytes / 1024**2:.2f} MiB")

    eager_output = benchmark(f"{name} eager", quantized, inputs)
    compiled = torch.compile(quantized, fullgraph=True, dynamic=False)
    compiled_output = benchmark(f"{name} compiled", compiled, inputs)
    # Quantized eager and compiled kernels can round differently.
    verify_output(f"{name} compiled vs eager", compiled_output, eager_output, tolerance / 2)
    for label, output in (("eager", eager_output), ("compiled", compiled_output)):
        verify_output(f"{name} {label} vs BF16", output, expected, tolerance)

@torch.inference_mode()
def compare_precision():
    print_environment()
    set_fp32_precision()
    torch.manual_seed(0)
    x = torch.randn(BATCH, WIDTH, device="cuda")
    fp32 = nn.Linear(WIDTH, WIDTH, device="cuda").eval()
    reference = benchmark("FP32 eager", fp32, x)

    # Allow TF32 matmul while keeping FP32 tensors, then restore IEEE FP32 math.
    torch.set_float32_matmul_precision("high")
    try:
        output = benchmark("FP32 with TF32 allowed", fp32, x)
    finally:
        set_fp32_precision()
    verify_output("TF32 vs FP32", output, reference, 0.01)
    for dtype in (torch.float16, torch.bfloat16):
        output = benchmark(f"AMP {dtype}", fp32, x, autocast_dtype=dtype)
        verify_output(f"AMP {dtype} vs FP32", output, reference, 0.02)

    inputs = x.bfloat16()
    before = torch.cuda.memory_allocated()
    dense = deepcopy(fp32).bfloat16()
    dense_bytes = torch.cuda.memory_allocated() - before
    print(f"BF16: live parameter allocation={dense_bytes / 1024**2:.2f} MiB")
    expected = benchmark("BF16 eager", dense, inputs)
    verify_output("BF16 storage vs FP32", expected, reference, 0.02)
    compiled_dense = torch.compile(dense, fullgraph=True, dynamic=False)
    torch.testing.assert_close(benchmark("BF16 compiled", compiled_dense, inputs), expected, rtol=2e-2, atol=2e-2)

    int8 = quantization.Int8WeightOnlyConfig(set_inductor_config=False)
    benchmark_quantized("INT8 weight-only", int8, dense, dense_bytes, inputs, expected, 0.03)

    if torch.cuda.get_device_capability() >= (8, 9) and hasattr(quantization, "Float8DynamicActivationFloat8WeightConfig"):
        fp8 = quantization.Float8DynamicActivationFloat8WeightConfig(granularity=quantization.PerTensor(), set_inductor_config=False)
        benchmark_quantized("FP8 dynamic activation and weight", fp8, dense, dense_bytes, inputs, expected, 0.08)
    else:
        print("FP8 dynamic activation and weight: SKIP (requires SM89+ and TorchAO FP8 support)")

def main():
    directory = reset_output_directory(Path(__file__).resolve().parent / "output")
    os.environ.update(compiler_cache_environment(directory))
    # The fresh process imports PyTorch after the external TF32 overrides are cleared.
    os.environ.pop("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", None)
    os.environ.pop("NVIDIA_TF32_OVERRIDE", None)
    process = get_context("spawn").Process(target=compare_precision)
    process.start()
    process.join()
    if process.exitcode != 0:
        raise RuntimeError(f"Precision and quantization benchmark exited with code {process.exitcode}")
    print("Finish")

if __name__ == "__main__":
    main()
