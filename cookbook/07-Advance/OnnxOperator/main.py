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

from pathlib import Path

import onnx
from onnx import TensorProto, helper
import torch

OUTPUT = Path(__file__).resolve().parent / "output"
SEQ, HEADS, KV_HEADS, WIDTH = 5, 4, 2, 16


class StandardGQA(torch.nn.Module):
    def forward(self, q, k, v):
        q = q.reshape(1, SEQ, HEADS, WIDTH).transpose(1, 2)
        k = k.reshape(1, SEQ, KV_HEADS, WIDTH).transpose(1, 2).repeat_interleave(HEADS // KV_HEADS, dim=1)
        v = v.reshape(1, SEQ, KV_HEADS, WIDTH).transpose(1, 2).repeat_interleave(HEADS // KV_HEADS, dim=1)
        future = torch.ones(SEQ, SEQ, dtype=torch.bool).triu(1)
        scores = (q @ k.transpose(-1, -2) / WIDTH**0.5).masked_fill(future, -1e9)
        return (scores.softmax(-1) @ v).transpose(1, 2).reshape(1, SEQ, HEADS * WIDTH)


def export_contrib(path):
    q = helper.make_tensor_value_info("q", TensorProto.FLOAT, [1, SEQ, HEADS * WIDTH])
    k, v = [helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, SEQ, KV_HEADS * WIDTH]) for name in ("k", "v")]
    output = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, SEQ, HEADS * WIDTH])
    lengths = helper.make_tensor("seqlens_k", TensorProto.INT32, [1], [SEQ - 1])
    total = helper.make_tensor("total_sequence_length", TensorProto.INT32, [], [SEQ])
    gqa = helper.make_node("GroupQueryAttention", ["q", "k", "v", "", "", lengths.name, total.name],
                           ["y", "present_key", "present_value"], domain="com.microsoft",
                           num_heads=HEADS, kv_num_heads=KV_HEADS)
    graph = helper.make_graph([gqa], "ort_gqa", [q, k, v], [output], initializer=[lengths, total])
    model = helper.make_model(graph, ir_version=10,
                              opset_imports=[helper.make_opsetid("", 18), helper.make_opsetid("com.microsoft", 1)])
    onnx.save(model, path)


@torch.inference_mode()
def main():
    OUTPUT.mkdir(exist_ok=True)
    paths = tuple(OUTPUT / f"{name}.onnx" for name in ("standard", "ort_gqa"))
    for path in paths:
        path.unlink(missing_ok=True)
    torch.manual_seed(0)
    args = tuple(torch.randn(1, SEQ, heads * WIDTH) for heads in (HEADS, KV_HEADS, KV_HEADS))
    feed = {name: x.numpy() for name, x in zip(("q", "k", "v"), args)}
    model = StandardGQA().eval()
    torch.onnx.export(model, args, paths[0], opset_version=18, input_names=list(feed),
                      output_names=["y"], dynamo=True, external_data=False)
    export_contrib(paths[1])
    for path in paths:
        onnx.checker.check_model(path)
        print(f"Exported and checked {path.name}")


if __name__ == "__main__":
    main()
