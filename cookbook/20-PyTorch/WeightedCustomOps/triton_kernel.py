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

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton

from utils import time_block

ELEMENTS = 1_000_003
REPEATS = 100
BLOCK_SIZE = 256

@triton.jit
def gated_add_kernel(x, gate, residual, out, n, block_size: tl.constexpr):
    indices = tl.program_id(0) * block_size + tl.arange(0, block_size)
    valid = indices < n
    values = tl.load(x + indices, valid, other=0.0)
    gates = tl.load(gate + indices, valid, other=0.0)
    skip = tl.load(residual + indices, valid, other=0.0)
    tl.store(out + indices, values * tl.sigmoid(gates) + skip, valid)

@triton_op("cookbook::gated_add", mutates_args={})
def gated_add_triton(x: torch.Tensor, gate: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    n = x.numel()
    wrap_triton(gated_add_kernel)[(triton.cdiv(n, BLOCK_SIZE), )](x, gate, residual, out, n, BLOCK_SIZE)
    return out

def gated_add(x, gate, residual):
    return x * gate.sigmoid() + residual

def benchmark(name, function, inputs):
    for _ in range(5):
        function(*inputs)
    torch.cuda.synchronize()
    with time_block(f"{name}, {REPEATS} calls"):
        for _ in range(REPEATS):
            output = function(*inputs)
        torch.cuda.synchronize()
    return output

@torch.inference_mode()
def demonstrate_triton_kernel():
    torch.manual_seed(0)
    inputs = tuple(torch.randn(ELEMENTS, device="cuda") for _ in range(3))
    expected = benchmark("eager ATen", gated_add, inputs)
    compiled = torch.compile(gated_add, fullgraph=True, dynamic=False)
    for name, function in (("Inductor", compiled), ("custom Triton", gated_add_triton)):
        output = benchmark(name, function, inputs)
        torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-6)
        print(f"{name}: parity=PASS")

    # Verify that a registered Triton operator can also run inside a full graph.
    compiled_triton = torch.compile(gated_add_triton, fullgraph=True, dynamic=False)
    torch.testing.assert_close(compiled_triton(*inputs), expected, rtol=1e-5, atol=1e-6)
    print("Compiled custom operator: parity=PASS")
