# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

import os
import platform
import sys
import tempfile
from multiprocessing import get_context
from pathlib import Path

import torch
from torch.utils.benchmark import Timer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import ATOL, INPUT_SHAPE, RTOL, MnistModel, time_block

BATCH = 16


@torch.inference_mode()
def benchmark(threads):
    torch.set_num_threads(threads)
    torch.manual_seed(0)
    model = MnistModel().eval()
    x = torch.randn(BATCH, *INPUT_SHAPE)
    expected = model(x)
    with tempfile.TemporaryDirectory(prefix=f"pytorch-cpu-{threads}-") as cache:
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = cache
        with time_block(f"Intra-op threads={threads}, Inductor first call"):
            compiled = torch.compile(model, fullgraph=True, dynamic=False)
            actual = compiled(x)
        torch.testing.assert_close(actual, expected, rtol=RTOL, atol=ATOL)
        for name, candidate in (("eager", model), ("Inductor", compiled)):
            measurement = Timer("candidate(x)", globals={"candidate": candidate, "x": x},
                                num_threads=threads).blocked_autorange(min_run_time=0.3)
            print(f"Intra-op threads={threads}, {name} p50={measurement.median * 1000:.3f} ms, parity=PASS")


def main():
    available_cpus = os.process_cpu_count() if hasattr(os, "process_cpu_count") else os.cpu_count()
    parallel_threads = min(4, available_cpus or 1)
    cpu_info = Path("/proc/cpuinfo")
    cpu_name = platform.processor() or platform.machine()
    if cpu_info.is_file():
        cpu_name = next((line.partition(":")[2].strip() for line in cpu_info.read_text().splitlines()
                         if line.startswith("model name")), cpu_name)
    print(f"PyTorch {torch.__version__}, CPU {cpu_name}")
    context = get_context("spawn")
    for threads in sorted({1, parallel_threads}):
        process = context.Process(target=benchmark, args=(threads,))
        process.start()
        process.join()
        if process.exitcode != 0:
            raise RuntimeError(f"CPU benchmark with {threads} threads exited with code {process.exitcode}")
    print("Finish")


if __name__ == "__main__":
    main()
