// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <ATen/ATen.h>
#include <c10/core/InferenceMode.h>
#include <c10/cuda/CUDAFunctions.h>
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>

#include <chrono>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

namespace
{
using Clock = std::chrono::steady_clock;

at::Tensor readFixture(const std::filesystem::path &path, at::IntArrayRef shape, at::ScalarType dtype)
{
    auto tensor = at::empty(shape, dtype);
    const auto bytes = static_cast<std::streamsize>(tensor.numel() * tensor.element_size());
    TORCH_CHECK(std::filesystem::file_size(path) == static_cast<std::uintmax_t>(bytes), "Unexpected fixture size: ", path.string());
    std::ifstream input(path, std::ios::binary);
    TORCH_CHECK(input.read(static_cast<char *>(tensor.data_ptr()), bytes), "Cannot read fixture: ", path.string());
    return tensor;
}

double elapsedMs(Clock::time_point start)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
} // namespace

int main(int argc, char *argv[])
{
    if (argc < 3)
    {
        std::cerr << "Usage: aoti_inference <model.pt2> <batch> [batch ...]\n";
        return 1;
    }

    try
    {
        const c10::InferenceMode inferenceMode;
        at::globalContext().setFloat32MatmulPrecision("highest");
        at::globalContext().setAllowTF32CuDNN(false);
        const std::filesystem::path package(argv[1]);
        const auto directory = package.parent_path();

        c10::cuda::device_synchronize();
        auto start = Clock::now();
        torch::inductor::AOTIModelPackageLoader loader(package.string());
        c10::cuda::device_synchronize();
        std::cout << std::fixed << std::setprecision(3) << "C++ package load " << elapsedMs(start) << " ms\n";

        for (int i = 2; i < argc; ++i)
        {
            std::size_t parsed = 0;
            const std::string batchArg(argv[i]);
            const auto batch = std::stoll(batchArg, &parsed);
            TORCH_CHECK(parsed == batchArg.size(), "Expected an integer batch size: ", batchArg);
            TORCH_CHECK(batch >= 1 && batch <= 16, "Batch must satisfy the exported range [1, 16]");
            const auto stem = "batch-" + std::to_string(batch);
            auto input = readFixture(directory / (stem + "-x.bin"), {batch, 1, 28, 28}, at::kFloat).to(at::kCUDA);
            const auto probabilities = readFixture(directory / (stem + "-prob.bin"), {batch, 10}, at::kFloat);
            const auto labels = readFixture(directory / (stem + "-label.bin"), {batch, 1}, at::kInt);

            c10::cuda::device_synchronize();
            start = Clock::now();
            const auto outputs = loader.run({input});
            c10::cuda::device_synchronize();
            const auto duration = elapsedMs(start);
            TORCH_CHECK(outputs.size() == 2 && outputs[0].sizes() == probabilities.sizes() && outputs[0].scalar_type() == at::kFloat
                        && outputs[1].sizes() == labels.sizes() && outputs[1].scalar_type() == at::kInt, "Unexpected outputs for batch ", batch);
            const auto output = outputs[0].cpu();
            const auto maxAbsDiff = (output - probabilities).abs().max().item<float>();
            TORCH_CHECK(at::allclose(output, probabilities, 1e-4, 1e-5), "Probability mismatch for batch ", batch, ", max abs diff ", maxAbsDiff);
            TORCH_CHECK(at::equal(outputs[1].cpu(), labels), "Label mismatch for batch ", batch);
            std::cout << "C++ batch=" << batch << " inference=" << duration << " ms\n";
        }
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
