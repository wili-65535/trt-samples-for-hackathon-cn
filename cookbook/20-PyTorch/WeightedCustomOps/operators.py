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
from pathlib import Path
from unittest.mock import patch

import torch
import triton
import triton.language as tl
from torch.library import register_autograd, register_fake, triton_op, wrap_triton
from torch.utils.cpp_extension import load

BLOCK_SIZE = 256
SOURCES = Path(__file__).resolve().parent

def check_inputs(x, weight, bias):
    torch._check(x.ndim == 2)
    torch._check(weight.ndim == 1 and bias.ndim == 1)
    torch._check(x.shape[1] == weight.shape[0])
    torch._check(x.shape[1] == bias.shape[0])
    torch._check(x.dtype == weight.dtype == bias.dtype == torch.float32)
    torch._check(x.is_cuda and x.device == weight.device == bias.device)
    torch._check(x.is_contiguous() and weight.is_contiguous() and bias.is_contiguous())

@triton.jit
def affine_kernel(x, weight, bias, output, count, width, block_size: tl.constexpr):
    index = tl.program_id(0) * block_size + tl.arange(0, block_size)
    valid = index < count
    channel = index % width
    value = tl.load(x + index, valid, other=0)
    scale = tl.load(weight + channel, valid, other=0)
    shift = tl.load(bias + channel, valid, other=0)
    tl.store(output + index, value * scale + shift, valid)

@triton_op("cookbook_weighted_triton::affine", mutates_args={})
def triton_affine(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    check_inputs(x, weight, bias)
    output = torch.empty_like(x)
    if x.numel() != 0:
        wrap_triton(affine_kernel)[(triton.cdiv(x.numel(), BLOCK_SIZE), )](x, weight, bias, output, x.numel(), x.shape[1], BLOCK_SIZE)
    return output

def setup_context(ctx, inputs, output):
    x, weight, _ = inputs
    ctx.save_for_backward(x, weight)

def backward(ctx, grad_output):
    x, weight = ctx.saved_tensors
    return grad_output * weight, (grad_output * x).sum(dim=0), grad_output.sum(dim=0)

register_autograd("cookbook_weighted_triton::affine", backward, setup_context=setup_context)

def build_cuda_operator(directory):
    major, minor = torch.cuda.get_device_capability()
    arch = os.environ.get("TORCH_CUDA_ARCH_LIST") or f"{major}.{minor}"
    with patch.dict(os.environ, {"TORCH_CUDA_ARCH_LIST": arch}):
        library_path = load(
            name="cookbook_weighted_cuda",
            sources=[str(SOURCES / "weighted_cuda.cu")],
            build_directory=str(directory),
            is_python_module=False,
        )

    @register_fake("cookbook_weighted_cuda::affine")
    def affine_fake(x, weight, bias):
        check_inputs(x, weight, bias)
        return torch.empty_like(x)

    register_autograd("cookbook_weighted_cuda::affine", backward, setup_context=setup_context)
    return library_path
