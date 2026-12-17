/*
 * Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

namespace
{
constexpr int kThreads = 256;

__global__ void channelAffine(
    float const *x,
    float const *weight,
    float const *bias,
    float       *output,
    int64_t      count,
    int64_t      width)
{
    int64_t const index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count)
    {
        int64_t const channel = index % width;
        output[index]         = x[index] * weight[channel] + bias[channel];
    }
}

at::Tensor channelAffineCuda(at::Tensor const &x, at::Tensor const &weight, at::Tensor const &bias)
{
    TORCH_CHECK(x.dim() == 2 && weight.dim() == 1 && bias.sizes() == weight.sizes() && x.size(1) == weight.size(0),
                "expected x[N, C], weight[C], bias[C]");
    TORCH_CHECK(x.scalar_type() == at::kFloat && weight.scalar_type() == at::kFloat && bias.scalar_type() == at::kFloat,
                "expected FP32 tensors");
    TORCH_CHECK(x.is_cuda() && weight.device() == x.device() && bias.device() == x.device(), "expected one CUDA device");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() && bias.is_contiguous(), "expected contiguous tensors");

    c10::cuda::CUDAGuard const guard(x.device());
    auto                       output = at::empty_like(x);
    int64_t const              count  = x.numel();
    if (count != 0)
    {
        auto const stream = c10::cuda::getCurrentCUDAStream(x.get_device());
        channelAffine<<<(count + kThreads - 1) / kThreads, kThreads, 0, stream.stream()>>>(
            x.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(), output.data_ptr<float>(), count, x.size(1));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return output;
}
} // namespace

TORCH_LIBRARY(cookbook_weighted_cuda, m)
{
    m.def("affine(Tensor x, Tensor weight, Tensor bias) -> Tensor");
}

TORCH_LIBRARY_IMPL(cookbook_weighted_cuda, CUDA, m)
{
    m.impl("affine", channelAffineCuda);
}
