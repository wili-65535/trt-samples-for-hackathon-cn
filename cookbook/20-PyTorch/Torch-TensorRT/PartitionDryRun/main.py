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

"""Compare Torch-TensorRT's proposed partitions with the built engines."""

import sys
from pathlib import Path

import torch
import torch_tensorrt
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from utils import print_environment, reset_output_directory


class TwoProjections(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Linear(32, 32)
        self.last = nn.Linear(32, 16)

    def forward(self, x):
        x = self.first(x).relu()
        x = torch.sin(x)
        return self.last(x).relu()


def trt_partitions(module):
    return {name: child for name, child in module.named_children() if name.startswith("_run_on_acc_")}


def contains_torch_sin(module):
    return any(node.target is torch.ops.aten.sin.default
               for child in module.modules() if isinstance(child, torch.fx.GraphModule)
               for node in child.graph.nodes)


@torch.inference_mode()
def main():
    print_environment()
    print(f"Torch-TensorRT {torch_tensorrt.__version__}")
    output = reset_output_directory(Path(__file__).resolve().parent / "output")
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("highest")
    model = TwoProjections().eval().cuda()
    x = torch.randn(4, 32, device="cuda")
    expected = model(x)

    for min_block_size, expected_partitions in ((1, 2), (16, 0)):
        report = output / f"min-block-{min_block_size}.txt"
        settings = {
            "arg_inputs": [x],
            "min_block_size": min_block_size,
            # Keep a predictable fallback even when sin has a TRT converter.
            "torch_executed_ops": {torch.ops.aten.sin.default},
            "use_explicit_typing": True,
            "disable_tf32": True,
            "timing_cache_path": str(output / "timing.cache"),
        }
        proposed = torch_tensorrt.dynamo.compile(torch.export.export(model, (x,)), dryrun=str(report), **settings)
        built = torch_tensorrt.dynamo.compile(torch.export.export(model, (x,)), **settings)
        proposed_partitions = trt_partitions(proposed)
        built_partitions = trt_partitions(built)
        assert len(proposed_partitions) == len(built_partitions) == expected_partitions
        assert all(isinstance(partition, torch.fx.GraphModule) for partition in proposed_partitions.values())
        assert all(not isinstance(partition, torch.fx.GraphModule) for partition in built_partitions.values())
        assert contains_torch_sin(built)
        torch.testing.assert_close(built(x), expected, rtol=1e-4, atol=1e-5)
        assert report.is_file() and report.stat().st_size > 0, f"Dry run report missing: {report}"
        print(f"min_block_size={min_block_size}: proposed={len(proposed_partitions)}, "
              f"built={len(built_partitions)}, PyTorch sin and numerical parity verified")


if __name__ == "__main__":
    main()
