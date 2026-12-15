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

import math
import os
import platform
import statistics
import subprocess
import sys
from multiprocessing import get_context
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import INPUT_SHAPE, NUM_CLASSES, MnistGatedGemm, make_input, print_environment, time_block, compiler_cache_environment, reset_output_directory

SOURCE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SOURCE_DIR / "output"
AOTI_DIR = OUTPUT_DIR / "aoti"
PACKAGE_PATH = AOTI_DIR / "model.pt2"
MODES = ("eager", "default", "reduce-overhead", "max-autotune")
BATCHES = (1, 2, 4, 8, 16)
BATCH_TRACE = (4, 8, 4, 12, 8, 16)
WARMUP = 10
SAMPLES = 30
CUDA_GRAPH_REPLAYS = 100
PROBABILITY_RTOL = 0.03
PROBABILITY_ATOL = 0.005

class DataBranchModel(torch.nn.Module):

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.sum() > 0:
            return x + 2
        return x - 2

def make_model(device="cuda"):
    torch.manual_seed(0)
    return MnistGatedGemm().eval().to(device).bfloat16()

def check_outputs(actual, expected):
    torch.testing.assert_close(actual[0], expected[0], rtol=PROBABILITY_RTOL, atol=PROBABILITY_ATOL)
    torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)

class CountingInductor:

    def __init__(self):
        self.graph_count = 0

    def __call__(self, graph, example_inputs):
        self.graph_count += 1
        return torch._inductor.compile(graph, example_inputs)

def time_call(model, x):
    torch.cuda.synchronize()
    with time_block() as timing:
        output = model(x)
        torch.cuda.synchronize()
    return output, timing.elapsed_ms

def steady_p50(model, x):
    for _ in range(WARMUP):
        model(x)
    return statistics.median(time_call(model, x)[1] for _ in range(SAMPLES))

def count_kernels(model, x):
    # Profile an already warmed call so compiler activity does not enter the count.
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as profiler:
        model(x)
        torch.cuda.synchronize()
    return sum(event.device_type == torch.autograd.DeviceType.CUDA and not event.name.lower().startswith(("memcpy", "memset")) for event in profiler.events())

@torch.inference_mode()
def benchmark(mode):
    from torch._dynamo.utils import counters

    print_environment()
    model = make_model()
    candidate = model if mode == "eager" else torch.compile(model, fullgraph=True, dynamic=False, mode=mode)
    for batch in BATCHES:
        x = make_input(batch).bfloat16()
        expected = model(x)
        torch.cuda.reset_peak_memory_stats()
        graphs_before = counters["stats"]["unique_graphs"]
        output, first_ms = time_call(candidate, x)
        graphs_after_first = counters["stats"]["unique_graphs"]
        check_outputs(output, expected)
        # A CUDA Graph may reuse its output buffer across calls.
        del output

        p50_ms = steady_p50(candidate, x)
        if counters["stats"]["unique_graphs"] != graphs_after_first:
            raise RuntimeError(f"Unexpected recompilation after the first call for {mode}, batch={batch}")
        peak_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
        kernels = count_kernels(candidate, x)
        print(f"batch={batch}, mode={mode}, first={first_ms:.3f} ms, steady_p50={p50_ms:.3f} ms, "
              f"new_graphs={graphs_after_first - graphs_before}, peak_allocated={peak_mib:.2f} MiB, CUDA kernels={kernels}, parity=PASS")

@torch.inference_mode()
def demonstrate_dynamic_shapes():
    model = make_model()
    inputs = [make_input(batch).bfloat16() for batch in BATCH_TRACE]
    references = [model(x) for x in inputs]
    for dynamic in (False, None, True):
        torch.compiler.reset()
        backend = CountingInductor()
        # With fullgraph=True, a graph break from an unsupported Python call raises an error.
        compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=dynamic)
        counts = []
        for x, expected in zip(inputs, references):
            check_outputs(compiled(x), expected)
            counts.append(backend.graph_count)
        if dynamic is False:
            assert counts[-1] == len(set(BATCH_TRACE)), counts
        print(f"dynamic={str(dynamic):5s}, batches={BATCH_TRACE}, cumulative compiles={tuple(counts)}, parity=PASS")

@torch.inference_mode()
def demonstrate_cuda_graph():
    batch = BATCHES[-1]
    model = make_model()
    x = make_input(batch).bfloat16()
    inputs = (x, x.neg())
    references = tuple(model(tensor) for tensor in inputs)
    assert not torch.equal(references[0][0], references[1][0]), "Use inputs with distinct probabilities"
    static_input = x.clone()

    caller = torch.cuda.current_stream()
    warmup = torch.cuda.Stream()
    warmup.wait_stream(caller)
    with torch.cuda.stream(warmup):
        for _ in range(3):
            model(static_input)
    caller.wait_stream(warmup)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with time_block(f"batch={batch}, manual CUDA Graph capture"):
        with torch.cuda.graph(graph):
            static_output = model(static_input)

    # Replay reuses captured addresses. Copy each request into the same input buffer.
    for index, (tensor, expected) in enumerate(zip(inputs, references), start=1):
        static_input.copy_(tensor)
        graph.replay()
        torch.testing.assert_close(static_output, expected, rtol=0, atol=0)
        print(f"Manual CUDA Graph input={index}, parity=PASS")

    torch.cuda.synchronize()
    with time_block(f"{CUDA_GRAPH_REPLAYS} manual CUDA Graph replays (input already copied)"):
        for _ in range(CUDA_GRAPH_REPLAYS):
            graph.replay()
        torch.cuda.synchronize()

@torch.inference_mode()
def benchmark_cpu(threads):
    from torch.utils.benchmark import Timer

    torch.set_num_threads(threads)
    batch = BATCHES[-1]
    model = make_model("cpu")
    x = make_input(batch, device="cpu").bfloat16()
    expected = model(x)
    with time_block(f"CPU batch={batch}, threads={threads}, Inductor first call"):
        compiled = torch.compile(model, fullgraph=True, dynamic=False)
        actual = compiled(x)
    check_outputs(actual, expected)
    for mode, candidate in (("eager", model), ("inductor", compiled)):
        for _ in range(WARMUP):
            candidate(x)
        measurement = Timer("candidate(x)", globals={"candidate": candidate, "x": x}, num_threads=threads).blocked_autorange(min_run_time=0.3)
        print(f"CPU batch={batch}, threads={threads}, mode={mode}, steady_p50={measurement.median * 1000:.3f} ms, parity=PASS")

def run_cpu_benchmarks():
    available_cpus = os.process_cpu_count() if hasattr(os, "process_cpu_count") else os.cpu_count()
    cpu_info = Path("/proc/cpuinfo")
    cpu_name = platform.processor() or platform.machine()
    if cpu_info.is_file():
        cpu_name = next((line.partition(":")[2].strip() for line in cpu_info.read_text().splitlines() if line.startswith("model name")), cpu_name)
    print(f"PyTorch {torch.__version__}, CPU {cpu_name}", flush=True)
    for threads in sorted({1, min(4, available_cpus or 1)}):
        cache = OUTPUT_DIR / f"cpu-{threads}"
        env = dict(os.environ, **compiler_cache_environment(cache))
        subprocess.run([sys.executable, "-u", "-c", "from main import benchmark_cpu; import sys; benchmark_cpu(int(sys.argv[1]))", str(threads)], cwd=SOURCE_DIR, env=env, check=True)

@torch.inference_mode()
def export_model():
    AOTI_DIR.mkdir(parents=True, exist_ok=True)
    model = make_model()
    x = make_input(8).bfloat16()
    with time_block("Export graph"):
        exported_model = torch.export.export(model, (x, ), dynamic_shapes=({0: torch.export.Dim("batch", min=1, max=16)}, ))
    print(f"Input constraints {exported_model.range_constraints}")

    export_module = exported_model.module()
    for batch in BATCHES:
        x = make_input(batch).bfloat16()
        prob, label = model(x)
        check_outputs(export_module(x), (prob, label))
        # NumPy writes the raw BF16 bits through a uint16 view.
        x.cpu().view(torch.uint16).numpy().tofile(AOTI_DIR / f"batch-{batch}-x.bin")
        prob.cpu().numpy().tofile(AOTI_DIR / f"batch-{batch}-prob.bin")
        label.cpu().numpy().tofile(AOTI_DIR / f"batch-{batch}-label.bin")

    with time_block("Compile and package (freezing + max_autotune)"):
        torch._inductor.aoti_compile_and_package(exported_model, package_path=str(PACKAGE_PATH), inductor_configs={"max_autotune": True})
    print(f"AOTI package {PACKAGE_PATH.stat().st_size / 1024:.1f} KiB")

@torch.inference_mode()
def run_in_python():
    torch.cuda.synchronize()
    with time_block("Python package load"):
        # device_index=-1 uses the current CUDA device. An explicit index such as 1
        # loads on cuda:1, so inference inputs must also be on cuda:1.
        model = torch._inductor.aoti_load_package(str(PACKAGE_PATH), run_single_threaded=True)
        torch.cuda.synchronize()
    for batch in BATCHES:
        x = torch.from_file(str(AOTI_DIR / f"batch-{batch}-x.bin"), size=batch * math.prod(INPUT_SHAPE), dtype=torch.bfloat16).reshape(batch, *INPUT_SHAPE).cuda()
        prob = torch.from_file(str(AOTI_DIR / f"batch-{batch}-prob.bin"), size=batch * NUM_CLASSES, dtype=torch.float32).reshape(batch, NUM_CLASSES)
        label = torch.from_file(str(AOTI_DIR / f"batch-{batch}-label.bin"), size=batch, dtype=torch.int32).reshape(batch, 1)
        output, first_ms = time_call(model, x)
        check_outputs(tuple(tensor.cpu() for tensor in output), (prob, label))
        del output
        p50_ms = steady_p50(model, x)
        print(f"batch={batch}, mode=aoti-python, first={first_ms:.3f} ms, steady_p50={p50_ms:.3f} ms, parity=PASS")

def run_aoti():
    print_environment()

    # Inductor reads this flag at import time. Set it in a fresh compiler process
    # so AOTI can fold weight-dependent constants without affecting JIT benchmarks.
    compile_env = dict(os.environ, TORCHINDUCTOR_FREEZING="1", **compiler_cache_environment(AOTI_DIR))
    subprocess.run([sys.executable, "-u", "-c", "from main import export_model; export_model()"], cwd=SOURCE_DIR, env=compile_env, check=True)

    # Python workflow, run inference in a new process to avoid using initialized CUDA
    python_runner = get_context("spawn").Process(target=run_in_python)
    python_runner.start()
    python_runner.join()
    if python_runner.exitcode != 0:
        raise RuntimeError(f"Python package runner exited with code {python_runner.exitcode}")

    # C++ workflow, run inference in a new process, both subprocess or multiprocessing are OK
    # Keep CMake products beside the package and reference tensors.
    major, minor = torch.cuda.get_device_capability()
    command = ["cmake", "-S", str(SOURCE_DIR), "-B", str(AOTI_DIR), "-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_PREFIX_PATH={torch.utils.cmake_prefix_path}", f"-DTORCH_CUDA_ARCH_LIST={major}.{minor}"]
    subprocess.run(command, check=True)
    subprocess.run(["cmake", "--build", str(AOTI_DIR), "--parallel", "2"], check=True)
    subprocess.run([str(AOTI_DIR / "aoti_inference"), str(PACKAGE_PATH), str(WARMUP), str(SAMPLES), *(str(batch) for batch in BATCHES)], check=True)

@torch.inference_mode()
def demonstrate_torchscript():
    print(f"PyTorch {torch.__version__}")
    model = DataBranchModel().eval()
    positive = torch.ones(4)
    negative = -positive
    directory = OUTPUT_DIR / "torchscript"
    directory.mkdir(parents=True, exist_ok=True)
    trace_path = str(directory / "trace.pt")
    script_path = str(directory / "script.pt")
    torch.jit.save(torch.jit.trace(model, (positive, )), trace_path)
    torch.jit.save(torch.jit.script(model), script_path)
    traced = torch.jit.load(trace_path, map_location="cpu")
    scripted = torch.jit.load(script_path, map_location="cpu")

    print("Loaded trace graph")
    print(traced.graph)
    print("Loaded script graph")
    print(scripted.graph)
    for x in (positive, negative):
        torch.testing.assert_close(scripted(x), model(x), rtol=0, atol=0)
    torch.testing.assert_close(traced(positive), model(positive), rtol=0, atol=0)
    trace_negative = traced(negative)
    torch.testing.assert_close(trace_negative, negative + 2, rtol=0, atol=0)
    assert not torch.equal(trace_negative, model(negative))
    print(f"Negative input, traced output {trace_negative.tolist()}, eager and scripted output {scripted(negative).tolist()}")
    print("Trace branch specialization and script correctness verified")

def main():
    reset_output_directory(OUTPUT_DIR)
    print("torch.compile modes", flush=True)
    for mode in MODES:
        # Separate processes keep each first-call measurement independent of Dynamo's in-memory cache.
        cache = OUTPUT_DIR / f"jit-{mode}"
        env = dict(os.environ, **compiler_cache_environment(cache))
        subprocess.run([sys.executable, "-u", "-c", "from main import benchmark; import sys; benchmark(sys.argv[1])", mode], cwd=SOURCE_DIR, env=env, check=True)

    print("\ntorch.compile dynamic shapes", flush=True)
    os.environ.update(compiler_cache_environment(OUTPUT_DIR / "dynamic-shapes"))
    demonstrate_dynamic_shapes()

    print("\nAOTInductor export and deployment", flush=True)
    run_aoti()

    print("\nManual CUDA Graph capture and replay", flush=True)
    demonstrate_cuda_graph()

    print("\nCPU eager and Inductor inference", flush=True)
    run_cpu_benchmarks()

    print("\nTorchScript (deprecated)", flush=True)
    demonstrate_torchscript()

    print("Finish")

if __name__ == "__main__":
    main()
