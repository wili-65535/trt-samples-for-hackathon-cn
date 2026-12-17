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
from concurrent.futures import ThreadPoolExecutor
from inspect import signature
from math import ceil
from pathlib import Path
from statistics import median
from threading import Barrier
from time import perf_counter
from unittest.mock import patch

import torch
from torch import nn
from torch._inductor.package import load_package as load_runner_pool
from torch.profiler import ProfilerActivity, profile, record_function

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import GraphReplay, MnistGatedGemm, compiler_cache_environment, make_input, print_environment, reset_output_directory, time_block

BATCHES = (1, 16)
REQUESTS_PER_STREAM = 4
SAMPLES = 60
AOTI_STREAM_CONFIGS = {"reorder_for_locality": False, "reorder_for_peak_memory": False}

class MnistProbabilities(MnistGatedGemm):

    def forward(self, x):
        probabilities, _ = super().forward(x)
        return probabilities

class TwoTowers(nn.Module):

    def __init__(self):
        super().__init__()
        self.left = MnistProbabilities()
        self.right = MnistProbabilities()

    def forward(self, x):
        return torch.cat((self.left(x), self.right(x)), dim=-1)

class ExplicitStreams(nn.Module):

    def __init__(self, left, right):
        super().__init__()
        self.left = left
        self.right = right

    def forward(self, x):
        caller = torch.cuda.current_stream()
        # Create the auxiliary stream before its events so the AOTI wrapper can map them.
        side = torch.cuda.Stream()
        ready = torch.cuda.Event()
        done = torch.cuda.Event()
        caller.record_event(ready)
        side.wait_event(ready)
        with torch.cuda.stream(side):
            left = self.left(x)
        side.record_event(done)
        right = self.right(x)
        caller.wait_event(done)
        return torch.cat((left, right), dim=-1)

class RunBranches:

    def __init__(self, left, right, parallel):
        self.left = left
        self.right = right
        self.side = torch.cuda.Stream() if parallel else None
        self.ready = torch.cuda.Event() if parallel else None
        self.done = torch.cuda.Event() if parallel else None

    def __call__(self, x):
        if self.side is None:
            return torch.cat((self.left(x), self.right(x)), dim=-1)

        caller = torch.cuda.current_stream()
        caller.record_event(self.ready)
        self.side.wait_event(self.ready)
        with torch.cuda.stream(self.side):
            left = self.left(x)
        self.side.record_event(self.done)
        right = self.right(x)
        caller.wait_event(self.done)
        # The caller consumes left, and the auxiliary stream reads x.
        x.record_stream(self.side)
        left.record_stream(caller)
        return torch.cat((left, right), dim=-1)

def build_package(model, example, path, inductor_configs=None):
    with time_block(f"Export {path.stem}"):
        exported = torch.export.export(model, (example, ), strict=True)
    with time_block(f"Compile and package {path.stem}"):
        torch._inductor.aoti_compile_and_package(exported, package_path=str(path), inductor_configs=inductor_configs)

def load_package(path):
    with time_block(f"Load {path.stem}"):
        return torch._inductor.aoti_load_package(str(path), run_single_threaded=True)

def benchmark(baseline, inputs, cases, reference_label, *, atol=5e-3):
    references = [baseline(x) for x in inputs]
    for label, run in cases.items():
        with time_block(f"{label} first call"):
            result = run(inputs[0])
            torch.cuda.current_stream().synchronize()
        torch.testing.assert_close(result, references[0], rtol=5e-3, atol=atol)
        max_error = 0.0
        for x, expected in zip(inputs, references):
            result = run(x)
            torch.testing.assert_close(result, expected, rtol=5e-3, atol=atol)
            max_error = max(max_error, (result.float() - expected.float()).abs().max().item())
        for _ in range(10):
            for x in inputs:
                run(x)
                torch.cuda.current_stream().synchronize()
        print(f"{label}: both inputs verified, max absolute error={max_error:.4g}")

    # All methods join their auxiliary work onto the caller before returning.
    # Time one completed request, including Python dispatch and graph input copy.
    caller = torch.cuda.current_stream()
    samples = {label: [] for label in cases}
    for iteration in range(SAMPLES):
        x = inputs[iteration % len(inputs)]
        for label, run in cases.items():
            start = perf_counter()
            run(x)
            caller.synchronize()
            samples[label].append((perf_counter() - start) * 1000)

    medians = {label: median(times) for label, times in samples.items()}
    for label, times in samples.items():
        p50 = medians[label]
        p95 = sorted(times)[ceil(0.95 * SAMPLES) - 1]
        speedup = medians[reference_label] / p50
        print(f"{label}: p50={p50:.3f} ms, p95={p95:.3f} ms, vs {reference_label}={speedup:.3f}x")

def build_explicit_package(model, example, path):
    # NGC 26.09's C++ wrapper determines the active stream but passes the
    # caller stream to the generated Triton launcher. Fix only that call
    # site during this export. Upstream codegen using streamN is left intact.
    from torch._inductor.codegen.cpp_wrapper_gpu import CppWrapperGpu, get_stream_name
    from torch._inductor.virtualized import V

    emit_kernel = CppWrapperGpu._generate_kernel_call_helper

    def emit_on_current_stream(wrapper, kernel_name, call_args, **kwargs):
        stream_idx = kwargs.get("current_stream_idx")
        if not (V.graph.aot_mode and stream_idx and kwargs.get("triton", True)):
            return emit_kernel(wrapper, kernel_name, call_args, **kwargs)

        write_aot = wrapper.wrapper_call.writeline_aot
        caller_suffix = ", this->device_idx_, stream, kernels, this->cubin_dir_);"

        def write_launch(line):
            if isinstance(line, str) and line.startswith(f"call_{kernel_name}(") and line.endswith(caller_suffix):
                line = line.removesuffix(caller_suffix)
                line += f", this->device_idx_, {get_stream_name(stream_idx)}, kernels, this->cubin_dir_);"
            write_aot(line)

        with patch.object(wrapper.wrapper_call, "writeline_aot", write_launch):
            return emit_kernel(wrapper, kernel_name, call_args, **kwargs)

    with patch.object(CppWrapperGpu, "_generate_kernel_call_helper", emit_on_current_stream):
        build_package(model, example, path, inductor_configs={**AOTI_STREAM_CONFIGS, "fx_graph_cache": False})

def build_aoti_routes(model, explicit, example, directory):
    full_path = directory / "full.pt2"
    explicit_path = directory / "explicit-streams.pt2"
    left_path = directory / "left.pt2"
    right_path = directory / "right.pt2"
    for target, path in ((model, full_path), (model.left, left_path), (model.right, right_path)):
        build_package(target, example, path, inductor_configs=AOTI_STREAM_CONFIGS)
    build_explicit_package(explicit, example, explicit_path)

    routes = {
        "AOTI full serial": load_package(full_path),
        "AOTI full explicit streams": load_package(explicit_path),
        "AOTI split serial": RunBranches(load_package(left_path), load_package(right_path), parallel=False),
        "AOTI split two streams": RunBranches(load_package(left_path), load_package(right_path), parallel=True),
    }
    with time_block("Capture AOTI CUDA Graphs"):
        routes.update({
            "AOTI full replay": GraphReplay(load_package(full_path), example),
            "AOTI split serial replay": GraphReplay(RunBranches(load_package(left_path), load_package(right_path), parallel=False), example),
            "AOTI split two streams replay": GraphReplay(RunBranches(load_package(left_path), load_package(right_path), parallel=True), example),
        })
    return full_path, routes

def save_stream_trace(routes, example, path):
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as profiler:
        for name, run in routes.items():
            with record_function(name):
                run(example)
                torch.cuda.synchronize()
    profiler.export_chrome_trace(str(path))
    print(f"Stream trace saved to {path}")

@torch.inference_mode()
def run_requests(model, stream, ready, x):
    with torch.cuda.stream(stream):
        ready.wait(timeout=30)
        outputs = [model(x) for _ in range(REQUESTS_PER_STREAM)]
    stream.synchronize()
    return outputs

def verify_concurrent(label, model, inputs, references):
    streams = [torch.cuda.Stream() for _ in inputs]
    ready = Barrier(len(streams))
    with ThreadPoolExecutor(max_workers=len(streams)) as pool:
        futures = [pool.submit(run_requests, model, stream, ready, x) for stream, x in zip(streams, inputs)]
        for future, reference in zip(futures, references):
            for actual in future.result():
                torch.testing.assert_close(actual, reference, rtol=5e-3, atol=5e-3)
    print(f"{label}: {len(streams)} caller streams, {len(streams) * REQUESTS_PER_STREAM} requests verified")

def verify_runner_pool(package, inputs, references):
    torch.cuda.synchronize()
    print("AOTI runner pool: each caller submits a complete two-tower request")
    for runners in (1, 2):
        pooled = load_runner_pool(str(package), num_runners=runners)
        verify_concurrent(f"num_runners={runners}", pooled, inputs, references)

    aoti_load_package = torch._inductor.aoti_load_package
    if "use_stream_affinity" in signature(aoti_load_package).parameters:
        pinned = aoti_load_package(str(package), num_runners=2, use_stream_affinity=True)
        verify_concurrent("num_runners=2, use_stream_affinity=True", pinned, inputs, references)
    else:
        print("use_stream_affinity=True: SKIP (unavailable in this PyTorch build)")

@torch.inference_mode()
def main():
    output_dir = reset_output_directory(Path(__file__).resolve().parent / "output")
    os.environ.update(compiler_cache_environment(output_dir))
    print_environment()
    torch.manual_seed(0)
    model = TwoTowers().eval().cuda().bfloat16()
    explicit = ExplicitStreams(model.left, model.right).eval()

    options = {"triton.cudagraphs": False, **AOTI_STREAM_CONFIGS}
    compiled = torch.compile(model, fullgraph=True, dynamic=False, options=options)
    compiled_explicit = torch.compile(explicit, fullgraph=True, dynamic=False, options=options)
    for batch in BATCHES:
        print(f"\nBatch {batch}, two BF16 MnistGatedGemm towers", flush=True)
        output = output_dir / f"batch-{batch}"
        output.mkdir()
        x = make_input(batch).bfloat16()
        inputs = (x, x.neg())
        cases = {
            "Eager serial": model,
            "Eager two streams": RunBranches(model.left, model.right, parallel=True),
            "Compile serial": compiled,
            "Compile explicit streams": compiled_explicit,
        }
        full_path, aoti = build_aoti_routes(model, explicit, x, output)
        cases.update(aoti)
        benchmark(model, inputs, cases, "AOTI full serial", atol=2e-3)
        save_stream_trace(cases, x, output / "streams.json")
        if batch == BATCHES[-1]:
            verify_runner_pool(full_path, inputs, [model(item) for item in inputs])

if __name__ == "__main__":
    main()

    print("Finish")
