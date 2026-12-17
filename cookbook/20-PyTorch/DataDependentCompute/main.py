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

import sys
import os
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import print_environment, compiler_cache_environment, reset_output_directory

CAPACITY = 4

class CompactRows(torch.nn.Module):

    def forward(self, x):
        indices = torch.nonzero(x[:, 0] > 0).squeeze(1)
        return x.index_select(0, indices).square()

def compact_padded(x):
    mask = x[:, 0] > 0
    indices = torch.nonzero_static(mask, size=CAPACITY, fill_value=-1).squeeze(1)
    rows = x.index_select(0, indices.clamp_min(0)).square()
    buffer = torch.where(indices[:, None] >= 0, rows, 0)
    return buffer, mask.sum()

def check_variable_output(name, run, inputs, references):
    shapes = []
    for x, expected in zip(inputs, references):
        output = run(x)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        shapes.append(tuple(output.shape))
    print(f"{name}: output shapes={shapes}, parity=PASS")

def check_cuda_graph(model, inputs, references):
    static_input = inputs[0].clone()
    warmup = torch.cuda.Stream()
    warmup.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup):
        for _ in range(3):
            compact_padded(static_input)
    torch.cuda.current_stream().wait_stream(warmup)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        buffer, count = compact_padded(static_input)

    for x, expected in zip(inputs, references):
        static_input.copy_(x)
        graph.replay()
        # Read the logical length on the host only after replay, here to check and handle overflow.
        total = int(count.item())
        valid = min(total, CAPACITY)
        assert total == expected.shape[0]
        assert buffer.shape == (CAPACITY, x.shape[1])
        torch.testing.assert_close(buffer[:valid], expected[:valid], rtol=0, atol=0)
        torch.testing.assert_close(buffer[valid:], torch.zeros_like(buffer[valid:]), rtol=0, atol=0)
        if total > CAPACITY:
            result = model(x)
            route = "eager fallback"
        else:
            result = buffer[:valid]
            route = "CUDA Graph"
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        print(f"CUDA Graph: buffer shape={tuple(buffer.shape)}, count={total}, result={route}, parity=PASS")

@torch.inference_mode()
def main():
    output_dir = reset_output_directory(Path(__file__).resolve().parent / "output")
    os.environ.update(compiler_cache_environment(output_dir))
    print_environment()
    selected_rows = ((), (1, 4), (0, 2, 3, 5), (0, 1, 2, 3, 4, 5))
    scores = torch.tensor(
        [[1 if index in rows else -1 for index in range(6)] for rows in selected_rows],
        device="cuda",
        dtype=torch.float32,
    )
    features = torch.arange(1, 7, device="cuda", dtype=torch.float32)
    inputs = [torch.stack((score, features), dim=1) for score in scores]
    references = [x[list(rows)].square() for x, rows in zip(inputs, selected_rows)]
    print(f"Input shape={tuple(inputs[0].shape)}, selected rows={tuple(map(len, selected_rows))}")

    model = CompactRows().eval()
    check_variable_output("eager", model, inputs, references)
    compiled = torch.compile(model, fullgraph=True, dynamic=False)
    check_variable_output("torch.compile", compiled, inputs, references)

    exported = torch.export.export(model, (inputs[1], ))
    print(f"torch.export range constraints: {exported.range_constraints}")
    check_variable_output("ExportedProgram", exported.module(), inputs, references)

    package = output_dir / "model.pt2"
    torch._inductor.aoti_compile_and_package(exported, package_path=str(package))
    loaded = torch._inductor.aoti_load_package(str(package))
    check_variable_output("AOTInductor", loaded, inputs, references)

    check_cuda_graph(model, inputs, references)
    print("Finish")

if __name__ == "__main__":
    main()
