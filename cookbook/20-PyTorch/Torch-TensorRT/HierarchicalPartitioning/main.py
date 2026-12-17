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
from pathlib import Path
from shutil import rmtree

import torch
import torch_tensorrt
from torch_tensorrt.dynamo import partitioning
from torch_tensorrt.dynamo._compiler import convert_module
from torch_tensorrt.dynamo._settings import CompilationSettings
from torch_tensorrt.dynamo.conversion._ConverterRegistry import DYNAMO_CONVERTERS
from torch_tensorrt.dynamo.lowering import get_decompositions, pre_export_lowering
from torch_tensorrt.dynamo.utils import get_output_metadata

OUTPUT = Path(__file__).resolve().parent / "output"


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.left = torch.nn.Linear(128, 256)
        self.right = torch.nn.Linear(256, 128)

    def forward(self, x):
        return self.right(torch.sin(self.left(x).relu())).relu()


@torch.inference_mode()
def main():
    if OUTPUT.exists():
        rmtree(OUTPUT)
    OUTPUT.mkdir()
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(OUTPUT / "inductor")
    os.environ["TRITON_CACHE_DIR"] = str(OUTPUT / "triton")
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("highest")
    model = Model().cuda().eval()
    x = torch.randn(32, 128, device="cuda")
    reference = model(x)
    graph = pre_export_lowering(torch.export.export(model, (x,))).run_decompositions(get_decompositions()).module()
    mixed, _ = partitioning.hierarchical_adjacency_partition(
        graph, min_block_size=1, backend_priority=["inductor", "tensorrt"],
        backend_support_map={"inductor": {"torch.ops.aten.sin.default"}, "tensorrt": DYNAMO_CONVERTERS.keys()},
        torch_executed_ops=set(), require_full_compilation=False, skip_fusion=True,
    )
    (OUTPUT / "partitions.txt").write_text(str(mixed.graph) + "\n")
    calls = []
    engines = []
    settings = CompilationSettings(disable_tf32=True, timing_cache_path=str(OUTPUT / "hierarchical.cache"))

    def inductor_backend(module, inputs):
        calls.append(str(module.graph))
        return torch._inductor.compile(module, inputs)

    for node in mixed.graph.nodes:
        if node.op != "call_module":
            continue
        name = str(node.target)
        child = mixed.get_submodule(name)
        if name.startswith("_run_on_acc_inductor"):
            mixed.set_submodule(name, torch.compile(child, backend=inductor_backend, fullgraph=True))
        elif name.startswith("_run_on_acc_tensorrt"):
            metadata = get_output_metadata(child)
            for key in ("val", "tensor_meta"):
                if key not in node.meta:
                    node.meta[key] = [item[key] for item in metadata if key in item]
            specs = partitioning.construct_submodule_inputs(child)
            engine = convert_module(child, specs, settings=settings, name=name)
            assert isinstance(engine, torch_tensorrt.dynamo.runtime.TorchTensorRTModule)
            engines.append(name)
            mixed.set_submodule(name, engine)

    torch.testing.assert_close(mixed(x), reference, atol=1e-5, rtol=1e-4)
    assert len(engines) == 2 and len(calls) == 1 and "aten.sin" in calls[0], (engines, calls)
    (OUTPUT / "inductor-fx.txt").write_text(calls[0] + "\n")
    print(f"Hierarchical route: TensorRT partitions={engines}, real Inductor compilations={len(calls)}")


if __name__ == "__main__":
    main()
