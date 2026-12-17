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
import statistics
import sys
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import torch
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import MnistGatedGemm, make_input, print_environment, time_block, compiler_cache_environment, reset_output_directory

BATCH = 16
SAMPLES = 50
PACKAGE = "model.pt2"
PROBABILITY_RTOL = 0.03
PROBABILITY_ATOL = 0.005

def make_workload():
    torch.manual_seed(0)
    model = MnistGatedGemm().eval().cuda().bfloat16()
    x = make_input(BATCH).bfloat16()
    return model, (x, x.neg())

@torch.inference_mode()
def build_package(directory):
    os.environ.update(compiler_cache_environment(directory / "aoti"))
    model, inputs = make_workload()
    torch.cuda.synchronize()
    with time_block("AOTI export"):
        exported = torch.export.export(model, (inputs[0], ))
    with time_block("AOTI compile and package"):
        torch._inductor.aoti_compile_and_package(exported, package_path=str(directory / PACKAGE))

def capture(model, static_input, label):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            model(static_input)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with time_block(f"{label} capture"):
        with torch.cuda.graph(graph):
            static_output = model(static_input)

    def run(x):
        if x is not static_input:
            static_input.copy_(x)
        graph.replay()
        return static_output

    return run

def measure(run, inputs):
    durations = []
    for index in range(SAMPLES):
        torch.cuda.synchronize()
        start = perf_counter()
        run(inputs[index % len(inputs)])
        torch.cuda.synchronize()
        durations.append((perf_counter() - start) * 1000)
    return statistics.median(durations), sorted(durations)[(95 * SAMPLES + 99) // 100 - 1]

@torch.inference_mode()
def benchmark(kind, use_graph, directory):
    label = f"{kind}+CUDA Graph" if use_graph else kind
    cache_dir = directory / (kind + ("-graph" if use_graph else "-direct"))
    os.environ.update(compiler_cache_environment(cache_dir))
    model, inputs = make_workload()
    references = [model(x) for x in inputs]
    assert not torch.equal(references[0][0], references[1][0]), "Use two requests with different probabilities"
    static_input = inputs[0].clone()
    torch.cuda.synchronize()

    if kind == "compile":
        compiled = torch.compile(model, fullgraph=True, dynamic=False, options={"triton.cudagraphs": use_graph})

        def run(x):
            if use_graph:
                torch.compiler.cudagraph_mark_step_begin()
            return compiled(x)
    elif kind == "aoti":
        with time_block(f"{label} package load"):
            loaded_model = torch._inductor.aoti_load_package(str(directory / PACKAGE), run_single_threaded=True)
            torch.cuda.synchronize()
        # Retain the loader and its weights when run is replaced by a replay callable.
        run = loaded_model
    else:
        run = model

    with time_block(f"{label} first call"):
        run(static_input)
        torch.cuda.synchronize()
    if use_graph and kind != "compile":
        run = capture(run, static_input, label)
    elif use_graph:
        # Inductor records its graph during the first few calls.
        with time_block(f"{label} warmup and recording"):
            for _ in range(5):
                run(static_input)
            torch.cuda.synchronize()

    probabilities = []
    for x, (expected_probabilities, expected_labels) in zip(inputs, references):
        actual_probabilities, actual_labels = run(x)
        torch.testing.assert_close(actual_probabilities, expected_probabilities, rtol=PROBABILITY_RTOL, atol=PROBABILITY_ATOL)
        torch.testing.assert_close(actual_labels, expected_labels, rtol=0, atol=0)
        # CUDA Graph replay can overwrite the probability buffer on the next call.
        probabilities.append(actual_probabilities.clone())
    assert not torch.equal(*probabilities), "Different requests must produce different probabilities"
    del actual_probabilities, actual_labels, probabilities
    static_input.copy_(inputs[0])
    for _ in range(10):
        run(static_input)
    prepared = measure(run, [static_input])
    requests = measure(run, inputs)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as profiler:
        run(static_input)
        torch.cuda.synchronize()
    launches = sum("cudagraphlaunch" in event.name.lower() for event in profiler.events())
    assert bool(launches) == use_graph, (label, launches)
    print(f"{label}: prepared p50/p95={prepared[0]:.3f}/{prepared[1]:.3f} ms, "
          f"request p50/p95={requests[0]:.3f}/{requests[1]:.3f} ms, CUDA Graph launches={launches}, probabilities and Top-1 parity=PASS")

def main():
    print_environment()
    context = get_context("spawn")
    directory = reset_output_directory(Path(__file__).resolve().parent / "output")
    jobs = [(build_package, (directory, ))]
    jobs += [(benchmark, (kind, use_graph, directory)) for kind in ("eager", "compile", "aoti") for use_graph in (False, True)]
    for target, args in jobs:
        process = context.Process(target=target, args=args)
        process.start()
        process.join()
        if process.exitcode != 0:
            raise RuntimeError(f"{target.__name__}{args[:-1]} exited with code {process.exitcode}")
    print("Finish")

if __name__ == "__main__":
    main()
