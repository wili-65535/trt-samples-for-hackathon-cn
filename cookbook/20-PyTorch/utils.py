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

from contextlib import contextmanager
from pathlib import Path
from shutil import rmtree
from time import perf_counter
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

INPUT_SHAPE = (1, 28, 28)
NUM_CLASSES = 10
RTOL = 1e-4
ATOL = 1e-5

def reset_output_directory(directory: Path) -> Path:
    """Clear the example's generated files before a run and keep new files after it."""
    if directory.is_symlink() or not directory.is_dir():
        directory.unlink(missing_ok=True)
        directory.mkdir()
    for artifact in directory.iterdir():
        if artifact.is_dir() and not artifact.is_symlink():
            rmtree(artifact)
        else:
            artifact.unlink()
    return directory

def compiler_cache_environment(directory: Path) -> dict[str, str]:
    return {"TORCHINDUCTOR_CACHE_DIR": str(directory / "inductor"), "TRITON_CACHE_DIR": str(directory / "triton")}

class MnistGatedGemm(nn.Module):
    """Combine the MNIST convolution stem with gated residual blocks and a dense FFN."""

    def __init__(self):
        super().__init__()
        width = 1024
        depth = 6
        bottleneck_width = 512
        self.conv1 = nn.Conv2d(1, 32, 5, padding=2)
        self.conv2 = nn.Conv2d(32, 64, 5, padding=2)
        self.project = nn.Linear(64, width)
        self.gain = nn.Parameter(torch.randn(depth, width) * 0.15 + 1.0)
        self.bias = nn.Parameter(torch.randn(depth, width) * 0.1)
        self.gate = nn.Parameter(torch.randn(depth, width) * 0.25 + 1.0)
        self.down = nn.Linear(width, bottleneck_width)
        self.up = nn.Linear(bottleneck_width, width)
        self.head = nn.Linear(width, NUM_CLASSES)
        self.expand = nn.Linear(width, 2 * width)
        self.contract = nn.Linear(2 * width, width)
        self.adapter_down = nn.Parameter(torch.randn(64, width) * 0.015)
        self.adapter_up = nn.Parameter(torch.randn(2 * width, 64) * 0.015)

    def forward(self, image):
        x = F.max_pool2d(F.relu(self.conv1(image)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = self.project(x.flatten(2).transpose(1, 2)).flatten(0, 1)
        for index in range(self.gain.shape[0]):
            if index == self.gain.shape[0] // 2:
                x = x + 0.1 * self.up(self.down(x).relu())
            update = (x * self.gain[index] + self.bias[index]).tanh()
            gate = self.gate[index].sigmoid()
            x = x + 0.2 * (update * gate + 0.125 * x.square())
        # Freezing can fold the fixed low-rank adapter into the expansion weight.
        weight = self.expand.weight + self.adapter_up @ self.adapter_down
        x = x + 0.1 * self.contract(F.gelu(F.linear(x, weight, self.expand.bias)))
        logits = self.head(x.unflatten(0, (image.shape[0], 49)).mean(dim=1))
        probabilities = logits.float().softmax(dim=1)
        labels = probabilities.argmax(dim=1, keepdim=True).to(torch.int32)
        return probabilities, labels

def set_fp32_precision():
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False

@contextmanager
def time_block(description: str | None = None):
    """Measure wall-clock time and print it on exit when a description is supplied."""
    timing = SimpleNamespace(elapsed_ms=None)
    start = perf_counter()
    try:
        yield timing
    finally:
        timing.elapsed_ms = (perf_counter() - start) * 1000
        if description is not None:
            print(f"{description}: {timing.elapsed_ms:.3f} ms")

def make_model():
    torch.manual_seed(0)
    return MnistGatedGemm().eval().cuda()

def make_input(batch=16, *, device="cuda"):
    generator = torch.Generator().manual_seed(batch)
    return torch.randn(batch, *INPUT_SHAPE, generator=generator).to(device)

def print_environment():
    major, minor = torch.cuda.get_device_capability()
    print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}, {torch.cuda.get_device_name()} (SM{major}{minor})")

class GraphReplay:

    def __init__(self, run, example):
        self.run = run  # Keep the AOTI loader and its weights alive across replays.
        self.static_input = example.clone()
        caller = torch.cuda.current_stream()
        capture_stream = torch.cuda.Stream()
        capture_stream.wait_stream(caller)
        with torch.cuda.stream(capture_stream):
            for _ in range(3):
                self.run(self.static_input)
        capture_stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=capture_stream):
            self.static_output = self.run(self.static_input)

    def __call__(self, x):
        self.static_input.copy_(x)
        self.graph.replay()
        return self.static_output
