/*
 * Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES.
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

#include <NvInferRuntime.h>
#include <cuda_runtime.h>
#include <cupti.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
constexpr size_t kElements{256};
constexpr size_t kBytes{kElements * sizeof(float)};

std::atomic<size_t> copyCount{0};
std::atomic<size_t> copyBytes{0};
std::atomic<size_t> droppedRecords{0};
std::atomic<CUptiResult> callbackStatus{CUPTI_SUCCESS};

class Logger : public nvinfer1::ILogger
{
public:
    void log(Severity severity, char const* text) noexcept override
    {
        if (severity <= Severity::kWARNING)
        {
            std::cerr << text << '\n';
        }
    }
};

void checkCuda(cudaError_t status)
{
    if (status != cudaSuccess)
    {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

void checkCupti(CUptiResult status)
{
    if (status != CUPTI_SUCCESS)
    {
        char const* message{};
        cuptiGetResultString(status, &message);
        throw std::runtime_error(message ? message : "Unknown CUPTI error");
    }
}

void CUPTIAPI requestBuffer(uint8_t** buffer, size_t* size, size_t* maxRecords)
{
    constexpr size_t kBufferSize{64 * 1024};
    *buffer = static_cast<uint8_t*>(std::malloc(kBufferSize));
    *size = *buffer ? kBufferSize : 0;
    *maxRecords = 0;
    if (!*buffer)
    {
        callbackStatus = CUPTI_ERROR_OUT_OF_MEMORY;
    }
}

void CUPTIAPI completeBuffer(CUcontext context, uint32_t streamId, uint8_t* buffer, size_t, size_t validSize)
{
    CUpti_Activity* activity{};
    if (validSize)
    {
        CUptiResult status{};
        while ((status = cuptiActivityGetNextRecord(buffer, validSize, &activity)) == CUPTI_SUCCESS)
        {
            if (activity->kind == CUPTI_ACTIVITY_KIND_MEMCPY)
            {
                auto const& copy = *reinterpret_cast<CUpti_ActivityMemcpy7 const*>(activity);
                if (copy.copyKind == CUPTI_ACTIVITY_MEMCPY_KIND_HTOD)
                {
                    ++copyCount;
                    copyBytes += copy.bytes;
                }
            }
        }
        if (status != CUPTI_ERROR_MAX_LIMIT_REACHED)
        {
            callbackStatus = status;
        }
    }
    size_t dropped{};
    auto const status = cuptiActivityGetNumDroppedRecords(context, streamId, &dropped);
    if (status != CUPTI_SUCCESS)
    {
        callbackStatus = status;
    }
    droppedRecords += dropped;
    std::free(buffer);
}

struct Buffers
{
    cudaStream_t stream{};
    float* hostInput{};
    float* deviceInput{};
    float* deviceOutput{};

    ~Buffers()
    {
        if (stream)
        {
            cudaStreamSynchronize(stream);
        }
        if (hostInput)
        {
            cudaFreeHost(hostInput);
        }
        cudaFree(deviceOutput);
        cudaFree(deviceInput);
        if (stream)
        {
            cudaStreamDestroy(stream);
        }
    }
};

void runRequest(nvinfer1::IExecutionContext& context, Buffers const& buffers, bool upload)
{
    if (upload)
    {
        checkCuda(cudaMemcpyAsync(buffers.deviceInput, buffers.hostInput, kBytes, cudaMemcpyHostToDevice,
            buffers.stream));
    }
    if (!context.enqueueV3(buffers.stream))
    {
        throw std::runtime_error("enqueueV3 failed");
    }
    checkCuda(cudaStreamSynchronize(buffers.stream));
}

void verifyOutput(Buffers const& buffers)
{
    std::array<float, kElements> output{};
    checkCuda(cudaMemcpyAsync(output.data(), buffers.deviceOutput, kBytes, cudaMemcpyDeviceToHost,
        buffers.stream));
    checkCuda(cudaStreamSynchronize(buffers.stream));
    for (size_t i = 0; i < output.size(); ++i)
    {
        if (output[i] != std::max(0.F, buffers.hostInput[i]))
        {
            throw std::runtime_error("Incorrect ReLU output at index " + std::to_string(i));
        }
    }
}

void measure(nvinfer1::IExecutionContext& context, Buffers const& buffers, bool upload)
{
    // Clear the previous output so verification exercises this request.
    checkCuda(cudaMemsetAsync(buffers.deviceOutput, 0, kBytes, buffers.stream));
    checkCuda(cudaStreamSynchronize(buffers.stream));
    copyCount = 0;
    copyBytes = 0;
    droppedRecords = 0;
    checkCupti(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY));
    runRequest(context, buffers, upload);
    checkCupti(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_MEMCPY));
    checkCupti(cuptiActivityFlushAll(0));
    checkCupti(callbackStatus);
    if (droppedRecords != 0)
    {
        throw std::runtime_error("CUPTI dropped memcpy records");
    }

    verifyOutput(buffers);
    std::cout << (upload ? "Host upload" : "Device-resident input") << ": HtoD count=" << copyCount
              << ", bytes=" << copyBytes << ", output passed\n";
    if (copyCount != (upload ? 1 : 0) || copyBytes != (upload ? kBytes : 0))
    {
        throw std::runtime_error("Unexpected HtoD activity");
    }
}
} // namespace

int main(int argc, char** argv)
try
{
    if (argc != 2)
    {
        throw std::runtime_error("Usage: cupti_memcpy relu.plan");
    }
    std::ifstream file(argv[1], std::ios::binary);
    std::vector<char> const plan{std::istreambuf_iterator<char>{file}, {}};
    if (plan.empty())
    {
        throw std::runtime_error("Could not read the serialized engine");
    }

    Buffers buffers;
    checkCuda(cudaStreamCreateWithFlags(&buffers.stream, cudaStreamNonBlocking));
    checkCuda(cudaMallocHost(&buffers.hostInput, kBytes));
    checkCuda(cudaMalloc(&buffers.deviceInput, kBytes));
    checkCuda(cudaMalloc(&buffers.deviceOutput, kBytes));
    for (size_t i = 0; i < kElements; ++i)
    {
        buffers.hostInput[i] = static_cast<float>(static_cast<int>(i) - 128);
    }

    Logger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime{nvinfer1::createInferRuntime(logger)};
    std::unique_ptr<nvinfer1::ICudaEngine> engine{
        runtime ? runtime->deserializeCudaEngine(plan.data(), plan.size()) : nullptr};
    std::unique_ptr<nvinfer1::IExecutionContext> context{engine ? engine->createExecutionContext() : nullptr};
    if (!context || !context->setTensorAddress("x", buffers.deviceInput)
        || !context->setTensorAddress("y", buffers.deviceOutput))
    {
        throw std::runtime_error("Could not initialize the TensorRT execution context");
    }

    runRequest(*context, buffers, true); // Preload input and warm up outside the CUPTI windows.
    checkCupti(cuptiActivityRegisterCallbacks(requestBuffer, completeBuffer));
    measure(*context, buffers, true);
    measure(*context, buffers, false);
    return EXIT_SUCCESS;
}
catch (std::exception const& error)
{
    std::cerr << error.what() << '\n';
    return EXIT_FAILURE;
}
