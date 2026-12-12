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
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import ATOL, RTOL, make_input, make_model, print_environment, set_fp32_precision

MODES = ("eager", "default", "reduce-overhead", "max-autotune")
BATCH = 16
BATCH_TRACE = (4, 8, 4, 12, 8, 16)


class CountingInductor:
    def __init__(self):
        self.graph_count = 0

    def __call__(self, graph, example_inputs):
        self.graph_count += 1
        return torch._inductor.compile(graph, example_inputs)


def time_call(model, x):
    torch.cuda.synchronize()
    start = time.perf_counter()
    output = model(x)
    torch.cuda.synchronize()
    return output, (time.perf_counter() - start) * 1000


def count_kernels(model, x):
    # Profile an already warmed call so compiler activity does not enter the count.
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as profiler:
        model(x)
        torch.cuda.synchronize()
    return sum(event.device_type == torch.autograd.DeviceType.CUDA and not event.name.lower().startswith(
        ("memcpy", "memset")) for event in profiler.events())


@torch.inference_mode()
def benchmark(mode):
    print_environment()
    set_fp32_precision()
    model = make_model()
    x = make_input(BATCH)
    expected = model(x)
    candidate = model if mode == "eager" else torch.compile(model, fullgraph=True, dynamic=False, mode=mode)
    torch.cuda.reset_peak_memory_stats()
    output, first_ms = time_call(candidate, x)
    torch.testing.assert_close(output, expected, rtol=RTOL, atol=ATOL)
    # A CUDA Graph may reuse its output buffer across calls.
    del output

    for _ in range(10):
        candidate(x)
    samples = [time_call(candidate, x)[1] for _ in range(30)]
    peak_mib = torch.cuda.max_memory_allocated() / (1024**2)
    kernels = count_kernels(candidate, x)
    print(f"batch={BATCH}, mode={mode}, first={first_ms:.3f} ms, steady_p50={statistics.median(samples):.3f} ms, "
          f"peak_allocated={peak_mib:.2f} MiB, CUDA kernels={kernels}, parity=PASS")


@torch.inference_mode()
def demonstrate_dynamic_shapes():
    set_fp32_precision()
    model = make_model()
    inputs = [make_input(batch) for batch in BATCH_TRACE]
    references = [model(x) for x in inputs]
    for dynamic in (False, None, True):
        torch.compiler.reset()
        backend = CountingInductor()
        # With fullgraph=True, a graph break from an unsupported Python call raises an error.
        compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=dynamic)
        counts = []
        for x, expected in zip(inputs, references):
            torch.testing.assert_close(compiled(x), expected, rtol=RTOL, atol=ATOL)
            counts.append(backend.graph_count)
        if dynamic is False:
            assert counts[-1] == len(set(BATCH_TRACE)), counts
        print(f"dynamic={str(dynamic):5s}, batches={BATCH_TRACE}, cumulative compiles={tuple(counts)}, parity=PASS")


if __name__ == "__main__":
    for mode in MODES:
        # Separate processes keep each first-call measurement independent of Dynamo's in-memory cache.
        with tempfile.TemporaryDirectory(prefix=f"pytorch-{mode}-") as directory:
            cache = Path(directory)
            env = dict(os.environ, TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"), TRITON_CACHE_DIR=str(cache / "triton"))
            subprocess.run([sys.executable, "-u", "-c",
                            "from main import benchmark; import sys; benchmark(sys.argv[1])",
                            mode], cwd=Path(__file__).resolve().parent, env=env, check=True)

    demonstrate_dynamic_shapes()
    print("Finish")
