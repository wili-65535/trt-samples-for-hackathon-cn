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
#include <c10/core/InferenceMode.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>
#include <vector>

namespace
{
at::Tensor readFixture(const std::filesystem::path& path, at::IntArrayRef shape)
{
    auto data = at::empty(shape, at::kFloat);
    const auto bytes = static_cast<std::streamsize>(data.numel() * data.element_size());
    TORCH_CHECK(std::filesystem::file_size(path) == static_cast<std::uintmax_t>(bytes),
        "Unexpected fixture size: ", path.string());
    std::ifstream file(path, std::ios::binary);
    TORCH_CHECK(file.read(static_cast<char*>(data.data_ptr()), bytes), "Cannot read ", path.string());
    return data;
}
} // namespace

int main(int argc, char** argv)
{
    if (argc < 3)
    {
        std::cerr << "Usage: hybrid_inference <hybrid.pt2> <batch> [batch ...]\n";
        return 1;
    }

    try
    {
        const c10::InferenceMode inferenceMode;
        const std::filesystem::path package(argv[1]);
        torch::inductor::AOTIModelPackageLoader loader(package.string(), "model", /*run_single_threaded=*/true);
        for (int i = 2; i < argc; ++i)
        {
            std::size_t parsed = 0;
            const std::string batchArg(argv[i]);
            const auto batch = std::stoll(batchArg, &parsed);
            TORCH_CHECK(parsed == batchArg.size() && batch >= 2 && batch <= 8, "Invalid batch: ", batchArg);
            const auto stem = package.parent_path() / ("batch-" + std::to_string(batch));
            const auto x = readFixture(stem.string() + "-x.bin", {batch, 32});
            const auto expected = readFixture(stem.string() + "-y.bin", {batch, 16});
            const std::vector<at::Tensor> inputs{x.to(at::kCUDA)};
            const auto outputs = loader.run(inputs);
            TORCH_CHECK(outputs.size() == 1 && outputs[0].sizes() == expected.sizes()
                    && outputs[0].scalar_type() == at::kFloat,
                "Unexpected package output for batch ", batch);
            const auto actual = outputs[0].cpu();
            TORCH_CHECK(at::allclose(actual, expected, 1e-4, 1e-5), "Mismatch for batch ", batch);
            std::cout << "C++ process: batch=" << batch << ", package output verified, max abs error="
                      << (actual - expected).abs().max().item<float>() << '\n';
        }
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
