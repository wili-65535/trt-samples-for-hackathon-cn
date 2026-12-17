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
from multiprocessing import get_context
from pathlib import Path

import torch
from torch import nn
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import GraphReplay, print_environment, time_block, compiler_cache_environment, reset_output_directory

BATCH = 13
INPUT_SIZE = 19
CHANNELS = 67
OUTPUT_SIZE = 11
KINDS = ("triton", "cuda")

class WeightedModel(nn.Module):

    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.projection = nn.Linear(INPUT_SIZE, CHANNELS)
        self.weight = nn.Parameter(torch.linspace(0.5, 1.5, CHANNELS))
        self.bias = nn.Parameter(torch.linspace(-0.2, 0.2, CHANNELS))
        self.head = nn.Linear(CHANNELS, OUTPUT_SIZE)

    def forward(self, x):
        hidden = self.projection(x)
        if self.kind == "triton":
            hidden = torch.ops.cookbook_weighted_triton.affine(hidden, self.weight, self.bias)
        elif self.kind == "cuda":
            hidden = torch.ops.cookbook_weighted_cuda.affine(hidden, self.weight, self.bias)
        else:
            hidden = hidden * self.weight + self.bias
        return self.head(torch.nn.functional.silu(hidden))

def verify(label, run, inputs, expected):
    for x, reference in zip(inputs, expected):
        torch.testing.assert_close(run(x), reference, rtol=1e-5, atol=1e-6)
    print(f"{label}: both inputs passed")

def train_gradients(model, run, example):
    model.zero_grad(set_to_none=True)
    x = example.detach().clone().requires_grad_()
    run(x).square().mean().backward()
    return (x.grad, *(parameter.grad for parameter in model.parameters()))

def verify_gradients(kind, model, baseline, example):
    reference = train_gradients(baseline, baseline, example)
    compiled = torch.compile(model, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    for label, run in (("eager", model), ("torch.compile", compiled)):
        result = train_gradients(model, run, example)
        assert all(grad is not None for grad in result)
        torch.testing.assert_close(result, reference, rtol=1e-5, atol=1e-6)
        print(f"{kind} {label} backward: input and all parameters passed")

def verify_auto_graph(kind, model, inputs, expected):
    compiled = torch.compile(model, fullgraph=True, dynamic=False, mode="reduce-overhead")
    for _ in range(4):
        verify_inputs = zip(inputs, expected)
        for x, reference in verify_inputs:
            torch.compiler.cudagraph_mark_step_begin()
            torch.testing.assert_close(compiled(x), reference, rtol=1e-5, atol=1e-6)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as profiler:
        torch.compiler.cudagraph_mark_step_begin()
        compiled(inputs[0])
        torch.cuda.synchronize()
    launches = sum("cudagraphlaunch" in event.name.lower() for event in profiler.events())
    print(f"{kind} reduce-overhead: both inputs passed, CUDA Graph launches={launches}")

@torch.inference_mode()
def verify_inference(kind, model, inputs, expected, directory):
    verify(f"{kind} eager", model, inputs, expected)
    compiled = torch.compile(model, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    verify(f"{kind} torch.compile fullgraph", compiled, inputs, expected)
    for label, run in (("eager", model), ("torch.compile", compiled)):
        verify(f"{kind} {label} + manual CUDA Graph", GraphReplay(run, inputs[0]), inputs, expected)
    verify_auto_graph(kind, model, inputs, expected)

    exported = torch.export.export(model, (inputs[0], ), strict=True)
    print(f"{kind} custom FX targets: {[str(node.target) for node in exported.graph.nodes if 'cookbook_weighted' in str(node.target)]}")
    exported_path = directory / f"{kind}-export.pt2"
    torch.export.save(exported, exported_path)
    verify(f"{kind} torch.export save/load", torch.export.load(exported_path).module(), inputs, expected)

    for method, module in (("trace", torch.jit.trace(model, (inputs[0], ))), ("script", torch.jit.script(model))):
        path = str(directory / f"{kind}-{method}.pt")
        torch.jit.save(module, path)
        verify(f"{kind} TorchScript {method} save/load", torch.jit.load(path), inputs, expected)

    with time_block(f"{kind} AOTI compile and package"):
        torch._inductor.aoti_compile_and_package(exported, package_path=str(directory / f"{kind}-aoti.pt2"))

@torch.inference_mode()
def run_packages(directory, library_path):
    data = torch.load(directory / "requests.pt", map_location="cuda", weights_only=True)
    for kind in KINDS:
        # Triton kernels are in the AOTI artifact. The CUDA op has a dispatcher
        # call, so load its native library before opening that package.
        if kind == "cuda":
            torch.ops.load_library(library_path)
        package = torch._inductor.aoti_load_package(str(directory / f"{kind}-aoti.pt2"), run_single_threaded=True)
        verify(f"{kind} AOTI in fresh process", package, data["inputs"], data["expected"])
        verify(f"{kind} AOTI + manual CUDA Graph", GraphReplay(package, data["inputs"][0]), data["inputs"], data["expected"])

def main():
    directory = reset_output_directory(Path(__file__).resolve().parent / "output")
    os.environ.update(compiler_cache_environment(directory))

    from operators import build_cuda_operator
    from triton_kernel import demonstrate_triton_kernel

    print_environment()
    print("\nTriton kernel and Inductor fusion", flush=True)
    demonstrate_triton_kernel()

    print("\nWeighted Triton and CUDA operators", flush=True)
    torch.manual_seed(0)
    baseline = WeightedModel("aten").eval().cuda()
    inputs = [torch.randn(BATCH, INPUT_SIZE, device="cuda") for _ in range(2)]
    with torch.no_grad():
        expected = [baseline(x) for x in inputs]

    with time_block("Build and register CUDA extension"):
        library_path = build_cuda_operator(directory)
    for kind in KINDS:
        model = WeightedModel(kind).eval().cuda()
        model.load_state_dict(baseline.state_dict())
        verify_gradients(kind, model, baseline, inputs[0])
        verify_inference(kind, model, inputs, expected, directory)

    torch.save({"inputs": inputs, "expected": expected}, directory / "requests.pt")
    process = get_context("spawn").Process(target=run_packages, args=(directory, library_path))
    process.start()
    process.join()
    if process.exitcode != 0:
        raise RuntimeError(f"AOTI validation exited with code {process.exitcode}")
    print("Finish")

if __name__ == "__main__":
    main()
