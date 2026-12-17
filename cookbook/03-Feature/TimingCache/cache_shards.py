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
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import tensorrt as trt
from tensorrt_cookbook import TRTWrapperV1, case_mark

WIDTHS = (256, 512)


def cache_keys(cache):
    return {str(key) for key in cache.queryKeys()}


def build(width, path, verify):
    wrapper = TRTWrapperV1(logger=trt.Logger.WARNING)
    network, config = wrapper.network, wrapper.builder_config
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_flag(trt.BuilderFlag.EDITABLE_TIMING_CACHE)
    if verify:
        config.set_flag(trt.BuilderFlag.ERROR_ON_TIMING_CACHE_MISS)
    cache = config.create_timing_cache(path.read_bytes() if verify else b"")
    original_keys = cache_keys(cache)
    assert config.set_timing_cache(cache, False)
    x = network.add_input("x", trt.float32, (128, width))
    weights = (np.arange(width * width, dtype=np.float32) % 5).reshape(width, width)
    w = network.add_constant(weights.shape, weights).get_output(0)
    op = trt.MatrixOperation.NONE
    y = network.add_matrix_multiply(x, op, w, op).get_output(0)
    y.name = "y"
    assert wrapper.build([y])
    if not verify:
        path.write_bytes(bytes(cache.serialize()))
        return

    # The builder can still introduce keys for some tactics. Require a stable key set on the warm route.
    assert cache_keys(cache) == original_keys
    data = (np.arange(128 * width, dtype=np.float32) % 7).reshape(128, width)
    wrapper.setup({"x": data}, b_print_io=False)
    wrapper.infer(b_print_io=False)
    np.testing.assert_array_equal(wrapper.buffer["y"][0], data @ weights)
    print(f"Width {width}: rebuilt from the merged cache with no new keys and verified output")


@case_mark
def case_merge_shards():
    script = Path(__file__).resolve()
    with TemporaryDirectory(prefix="trt-timing-shards-") as directory:
        paths = [Path(directory) / f"width-{width}.cache" for width in WIDTHS]
        merged = Path(directory) / "merged.cache"
        for width, path in zip(WIDTHS, paths, strict=True):
            subprocess.run([sys.executable, script, "shard", str(width), path], check=True)

        wrapper = TRTWrapperV1(logger=trt.Logger.WARNING)
        config = wrapper.builder_config
        left, right = [config.create_timing_cache(path.read_bytes()) for path in paths]
        left_keys, right_keys = cache_keys(left), cache_keys(right)
        assert left_keys - right_keys and right_keys - left_keys
        assert left.combine(right, False)
        assert cache_keys(left) == left_keys | right_keys
        merged.write_bytes(bytes(left.serialize()))
        print(f"Cache shards: {len(left_keys)} and {len(right_keys)} keys, merged: {len(cache_keys(left))}", flush=True)

        for width in WIDTHS:
            subprocess.run([sys.executable, script, "verify", str(width), merged], check=True)


if __name__ == "__main__":
    if len(sys.argv) == 4:
        build(int(sys.argv[2]), Path(sys.argv[3]), sys.argv[1] == "verify")
    else:
        case_merge_shards()
