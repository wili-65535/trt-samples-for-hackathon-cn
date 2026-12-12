# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

from math import ceil
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import GraphReplay, print_environment, time_block

BATCH_SIZES = (16, 1024)
WIDTH = 512
DTYPE = torch.float16
SAMPLES = 60
AOTI_STREAM_CONFIGS = {"reorder_for_locality": False, "reorder_for_peak_memory": False}


class Branch(nn.Module):

    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(WIDTH, WIDTH, bias=False) for _ in range(4))

    def forward(self, x):
        for layer in self.layers:
            x = torch.addmm(x, x, layer.weight.t())
        return x


class ForkJoin(nn.Module):

    def __init__(self):
        super().__init__()
        self.left = Branch()
        self.right = Branch()

    def forward(self, x):
        return torch.cat((self.left(x), self.right(x)), dim=-1)


class ExplicitStreams(ForkJoin):

    def forward(self, x):
        caller = torch.cuda.current_stream()
        # In the tested AOTI build, creating the stream before the events aligns
        # the auxiliary stream slot used by both the kernels and the events.
        side = torch.cuda.Stream()
        ready = torch.cuda.Event()
        done = torch.cuda.Event()
        caller.record_event(ready)
        side.wait_event(ready)
        with torch.cuda.stream(side):
            left = self.left(x)
        right = self.right(x)
        side.record_event(done)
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


def make_workload(batch):
    torch.manual_seed(0)
    baseline = ForkJoin().eval().to(device="cuda", dtype=DTYPE)
    inputs = [torch.randn(batch, WIDTH, device="cuda", dtype=DTYPE) for _ in range(2)]
    return baseline, inputs


def make_explicit_model(baseline):
    model = ExplicitStreams().eval().to(device="cuda", dtype=DTYPE)
    model.load_state_dict(baseline.state_dict())
    return model


def build_package(model, example, path, inductor_configs=None):
    with time_block(f"Export {path.stem}"):
        exported = torch.export.export(model, (example,), strict=True)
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


def print_workload(batch):
    print(f"\nBatch {batch}, width {WIDTH}, {DTYPE}, four residual GEMMs per branch", flush=True)
