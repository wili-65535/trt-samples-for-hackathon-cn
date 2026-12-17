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

from collections.abc import Callable

import torch
from torch.fx import GraphModule, symbolic_trace

class Pointwise(torch.nn.Module):

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x.sin() + x).relu()

@torch.inference_mode()
def main():
    print(f"PyTorch {torch.__version__}")
    model = Pointwise().eval()
    torch.manual_seed(0)
    x4, x7 = torch.randn(4, 8), torch.randn(7, 8)
    graphs: list[GraphModule] = []

    def inspect_backend(graph: GraphModule, example_inputs: list[torch.Tensor]) -> Callable:
        graphs.append(graph)
        print(f"Dynamo capture {len(graphs)}, input shapes {[tuple(t.shape) for t in example_inputs]}")
        print(graph.code)
        return graph.forward

    compiled = torch.compile(model, backend=inspect_backend, fullgraph=True, dynamic=False)
    for x, expected_captures in ((x4, 1), (x7, 2), (x4, 2)):
        torch.testing.assert_close(compiled(x), model(x))
        assert len(graphs) == expected_captures
        print(f"Batch {x.shape[0]}, total Dynamo captures {len(graphs)}")

    fx_module = symbolic_trace(model)
    print("Classic torch.fx.symbolic_trace")
    print(fx_module.graph)
    torch.testing.assert_close(fx_module(x4), model(x4))

    exported = torch.export.export(model, (x4, ), strict=True)
    print("torch.export ATen-level FX graph")
    print(exported.graph_module.graph)
    torch.testing.assert_close(exported.module()(x4), model(x4))
    print("Finish")

if __name__ == "__main__":
    main()
