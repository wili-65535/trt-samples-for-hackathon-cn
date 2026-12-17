// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

extern "C" __global__ void saxpy(float alpha, const float *__restrict__ x, float *__restrict__ y, unsigned int n)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        y[i] = alpha * x[i] + y[i];
    }
}

void checkCuda(cudaError_t status, const char *operation)
{
    if (status != cudaSuccess)
    {
        std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

int main()
{
    constexpr unsigned int count = 257;
    constexpr unsigned int threads = 128;
    constexpr unsigned int blocks = (count + threads - 1) / threads;
    constexpr unsigned int slots = blocks * threads;
    constexpr float alpha = 2.0f;
    float *x = nullptr;
    float *y = nullptr;
    checkCuda(cudaMallocManaged(&x, slots * sizeof(float)), "allocate x");
    checkCuda(cudaMallocManaged(&y, slots * sizeof(float)), "allocate y");

    for (unsigned int i = 0; i < slots; ++i)
    {
        x[i] = static_cast<float>(i % 17) - 8.0f;
        y[i] = static_cast<float>(i % 11) - 5.0f;
    }

    saxpy<<<blocks, threads>>>(alpha, x, y, count);
    checkCuda(cudaGetLastError(), "launch saxpy");
    checkCuda(cudaDeviceSynchronize(), "finish saxpy");

    bool valid = true;
    for (unsigned int i = 0; i < slots; ++i)
    {
        const float initialY = static_cast<float>(i % 11) - 5.0f;
        const float expected = i < count ? alpha * x[i] + initialY : initialY;
        if (y[i] != expected)
        {
            std::fprintf(stderr, "y[%u] = %g, expected %g\n", i, y[i], expected);
            valid = false;
            break;
        }
    }
    checkCuda(cudaFree(y), "free y");
    checkCuda(cudaFree(x), "free x");

    if (!valid)
    {
        return EXIT_FAILURE;
    }
    std::printf("Verified %u SAXPY results and %u untouched tail elements.\n", count, slots - count);
    return EXIT_SUCCESS;
}
