# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

import sys
from copy import deepcopy
from pathlib import Path

import torch
from torch import nn
from torchao.quantization import Int8WeightOnlyConfig, quantize_

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import print_environment, time_block

WIDTH = 4096
REPEATS = 30


def benchmark(name, model, x):
    for _ in range(5):
        model(x)
    torch.cuda.synchronize()
    with time_block(f"{name}, {REPEATS} calls"):
        for _ in range(REPEATS):
            output = model(x)
        torch.cuda.synchronize()
    return output.float()


@torch.inference_mode()
def main():
    print_environment()
    torch.manual_seed(0)
    x = torch.randn(16, WIDTH, device="cuda", dtype=torch.bfloat16)
    before = torch.cuda.memory_allocated()
    dense = nn.Linear(WIDTH, WIDTH, device="cuda", dtype=torch.bfloat16).eval()
    dense_bytes = torch.cuda.memory_allocated() - before
    before = torch.cuda.memory_allocated()
    quantized = deepcopy(dense)
    quantize_(quantized, Int8WeightOnlyConfig(set_inductor_config=False))
    quantized_bytes = torch.cuda.memory_allocated() - before
    assert 0 < quantized_bytes < dense_bytes, (quantized_bytes, dense_bytes)
    print(f"Live parameter allocation: BF16 {dense_bytes / 1024**2:.2f} MiB, INT8 {quantized_bytes / 1024**2:.2f} MiB")

    expected = benchmark("BF16 eager", dense, x)
    compiled_dense = torch.compile(dense, fullgraph=True, dynamic=False)
    torch.testing.assert_close(benchmark("BF16 compiled", compiled_dense, x), expected, rtol=2e-2, atol=2e-2)
    quantized_eager = benchmark("INT8 weight-only eager", quantized, x)
    compiled_quantized = torch.compile(quantized, fullgraph=True, dynamic=False)
    compiled_output = benchmark("INT8 weight-only compiled", compiled_quantized, x)
    torch.testing.assert_close(compiled_output, quantized_eager, rtol=2e-2, atol=2e-2)
    for label, output in (("eager", quantized_eager), ("compiled", compiled_output)):
        relative_l2 = ((output - expected).norm() / expected.norm()).item()
        assert relative_l2 < 0.03, relative_l2
        print(f"INT8 {label}: relative L2 error={relative_l2:.4f}, parity=PASS")
    print("Finish")


if __name__ == "__main__":
    main()
