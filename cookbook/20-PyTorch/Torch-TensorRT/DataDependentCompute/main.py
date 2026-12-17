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

"""Run a data-dependent output in TensorRT through the Torch-TensorRT frontend."""

from pathlib import Path

import torch
import torch_tensorrt


class NonZero(torch.nn.Module):
    def forward(self, x):
        return torch.nonzero(x)


@torch.inference_mode()
def main():
    output = Path(__file__).resolve().parent / "output"
    output.mkdir(exist_ok=True)
    timing_cache = output / "timing.cache"
    timing_cache.unlink(missing_ok=True)

    mixed = torch.tensor([[0, 1, 0, 2], [3, 0, 0, 0], [0, 4, 5, 0]], dtype=torch.float32, device="cuda")
    empty = torch.zeros_like(mixed)
    model = NonZero().eval()
    exported = torch.export.export(model, (mixed,))
    compiled = torch_tensorrt.dynamo.compile(
        exported, arg_inputs=[mixed], min_block_size=1, timing_cache_path=str(timing_cache),
    )
    runtime, = [module for module in compiled.modules() if hasattr(module, "requires_output_allocator")]
    assert runtime.requires_output_allocator
    print("The nonzero converter requests TensorRT output allocation")

    for x, count in ((mixed, 5), (empty, 0)):
        actual = compiled(x)
        assert tuple(actual.shape) == (count, 2)
        torch.testing.assert_close(actual, model(x), rtol=0, atol=0)
        print(f"input={tuple(x.shape)}, output={tuple(actual.shape)}, exact indices verified")


if __name__ == "__main__":
    main()
