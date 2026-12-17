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

#include "AddScalarPlugin.h"

#include <cassert>
#include <cstdio>
#include <memory>
#include <new>
#include <string>

using namespace nvinfer1;

class DemoLogger : public ILogger {
    void log(Severity severity, char const* message) noexcept override {
        if (severity <= Severity::kWARNING) std::fprintf(stderr, "%s\n", message);
    }
};

class Weight : public IPluginResource {
public:
    explicit Weight(float value) : value(value) {}
    static inline int allocations{}, releases{};
    float* device{};

    IPluginResource* clone() noexcept override {
        auto* resource = new (std::nothrow) Weight(value);
        if (!resource) return nullptr;
        if (cudaMalloc(&resource->device, sizeof(float)) != cudaSuccess
            || cudaMemcpy(resource->device, &value, sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            if (resource->device) cudaFree(resource->device);
            delete resource;
            return nullptr;
        }
        ++allocations;
        return resource;
    }

    int32_t release() noexcept override {
        auto status = cudaFree(device);
        device = nullptr;
        ++releases;
        return status == cudaSuccess ? 0 : -1;
    }

private:
    float value;
};

__global__ void addShared(float const* input, float const* weight, float* output) {
    output[threadIdx.x] = input[threadIdx.x] + *weight;
}

constexpr char name[]{"SharedWeightsDemo"};
constexpr int elements = 32;

class SharedAdd : public AddScalarPlugin {
public:
    explicit SharedAdd(float value) : AddScalarPlugin(value), bias(value) {}

    ~SharedAdd() override {
        if (resource) getPluginRegistry()->releasePluginResource(key.c_str());
    }

    char const* getPluginName() const noexcept override { return name; }

    IPluginV3* clone() noexcept override { return new (std::nothrow) SharedAdd(bias); }

    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override {
        int device{};
        if (cudaGetDevice(&device) != cudaSuccess) return nullptr;
        try {
            auto copy = std::make_unique<SharedAdd>(bias);
            // The only accepted weights are exact integer biases; the key includes device and value.
            copy->key = std::string(name) + "/" + std::to_string(device) + "/" + std::to_string(bias);
            Weight prototype(bias);
            copy->resource = static_cast<Weight*>(getPluginRegistry()->acquirePluginResource(copy->key.c_str(), &prototype));
            return copy->resource ? copy.release() : nullptr;
        } catch (...) {
            return nullptr;
        }
    }

    int32_t enqueue(PluginTensorDesc const*, PluginTensorDesc const*, void const* const* inputs,
        void* const* outputs, void*, cudaStream_t stream) noexcept override {
        if (!resource) return -1;
        addShared<<<1, elements, 0, stream>>>(static_cast<float const*>(inputs[0]), resource->device,
            static_cast<float*>(outputs[0]));
        return cudaGetLastError() == cudaSuccess ? 0 : -1;
    }

    bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* tensors,
        int32_t, int32_t) noexcept override {
        return tensors[pos].desc.type == DataType::kFLOAT && tensors[pos].desc.format == TensorFormat::kLINEAR;
    }

    PluginFieldCollection const* getFieldsToSerialize() noexcept override {
        field = PluginField{"bias", &bias, PluginFieldType::kFLOAT32, 1};
        fields = PluginFieldCollection{1, &field};
        return &fields;
    }

private:
    float bias;
    std::string key;
    Weight* resource{};
    PluginField field{};
    PluginFieldCollection fields{};
};

class Creator : public IPluginCreatorV3One {
public:
    char const* getPluginName() const noexcept override { return name; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return ""; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fields; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* data, TensorRTPhase) noexcept override {
        if (!data || data->nbFields != 1 || !data->fields[0].data) return nullptr;
        return new (std::nothrow) SharedAdd(*static_cast<float const*>(data->fields[0].data));
    }
private:
    PluginField field{"bias", nullptr, PluginFieldType::kFLOAT32, 1};
    PluginFieldCollection fields{1, &field};
};

REGISTER_TENSORRT_PLUGIN(Creator);

std::unique_ptr<IHostMemory> buildPlan(DemoLogger& logger, float bias) {
    SharedAdd plugin(bias);
    std::unique_ptr<IBuilder> builder(createInferBuilder(logger));
    std::unique_ptr<INetworkDefinition> network(builder->createNetworkV2(0));
    std::unique_ptr<IBuilderConfig> config(builder->createBuilderConfig());
    auto* input = network->addInput("x", DataType::kFLOAT, Dims{1, {elements}});
    auto* layer = network->addPluginV3(&input, 1, nullptr, 0, plugin);
    assert(layer);
    auto* output = layer->getOutput(0);
    output->setName("y");
    network->markOutput(*output);
    std::unique_ptr<IHostMemory> plan(builder->buildSerializedNetwork(*network, *config));
    assert(plan);
    return plan;
}

std::unique_ptr<ICudaEngine> loadPlan(IRuntime& runtime, IHostMemory const& plan) {
    std::unique_ptr<ICudaEngine> engine(runtime.deserializeCudaEngine(plan.data(), plan.size()));
    assert(engine);
    return engine;
}

struct Buffers {
    cudaStream_t stream{};
    float *input{}, *output{};
    Buffers() {
        assert(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);
        assert(cudaMalloc(&input, elements * sizeof(float)) == cudaSuccess);
        assert(cudaMalloc(&output, elements * sizeof(float)) == cudaSuccess);
    }
    ~Buffers() {
        cudaFree(output);
        cudaFree(input);
        cudaStreamDestroy(stream);
    }
    void check(IExecutionContext& context, float bias) {
        float hostInput[elements], hostOutput[elements];
        for (int i = 0; i < elements; ++i) hostInput[i] = float(i);
        assert(cudaMemcpyAsync(input, hostInput, sizeof(hostInput), cudaMemcpyHostToDevice, stream) == cudaSuccess);
        assert(context.setTensorAddress("x", input) && context.setTensorAddress("y", output));
        assert(context.enqueueV3(stream));
        assert(cudaMemcpyAsync(hostOutput, output, sizeof(hostOutput), cudaMemcpyDeviceToHost, stream) == cudaSuccess);
        assert(cudaStreamSynchronize(stream) == cudaSuccess);
        for (int i = 0; i < elements; ++i) assert(hostOutput[i] == hostInput[i] + bias);
    }
};

int main() {
    DemoLogger logger;
    auto one = buildPlan(logger, 1);
    auto three = buildPlan(logger, 3);
    assert(Weight::allocations == Weight::releases);
    Weight::allocations = Weight::releases = 0;
    Buffers buffers;
    std::unique_ptr<IRuntime> runtime(createInferRuntime(logger));
    auto a = loadPlan(*runtime, *one);
    auto b = loadPlan(*runtime, *one);
    auto c = loadPlan(*runtime, *three);
    std::unique_ptr<IExecutionContext> first(a->createExecutionContext());
    std::unique_ptr<IExecutionContext> second(b->createExecutionContext());
    std::unique_ptr<IExecutionContext> other(c->createExecutionContext());
    assert(first && second && other && Weight::allocations == 2);
    buffers.check(*first, 1);
    buffers.check(*second, 1);
    buffers.check(*other, 3);
    first.reset();
    a.reset();
    assert(Weight::releases == 0);
    buffers.check(*second, 1);
    second.reset();
    b.reset();
    assert(Weight::releases == 1);
    buffers.check(*other, 3);
    other.reset();
    c.reset();
    assert(Weight::releases == 2);
    std::printf("Three execution contexts, two GPU resource allocations and two releases verified\n");
}
