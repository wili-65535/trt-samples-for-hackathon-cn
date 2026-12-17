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
from tempfile import TemporaryDirectory

import tensorrt as trt

from tensorrt_cookbook import TRTWrapperV1, build_mnist_network_trt, print_engine_io_information

def check_engine_loading():
    with TemporaryDirectory() as directory:
        tw = TRTWrapperV1()
        assert tw.build(build_mnist_network_trt(tw))
        trt_file = Path(directory) / "model-trained.trt"
        assert tw.serialize_engine(trt_file)
        truncated_plan = Path(directory) / "truncated.plan"
        truncated_plan.write_bytes(trt_file.read_bytes()[:32])
        assert not print_engine_io_information(trt_file=truncated_plan), "Truncated plan was accepted"
        print("Truncated plan rejected without an exception")

        try:
            from tensorrt_cookbook import parse_engine_information
        except ImportError:
            print("The optional internal engine parser is unavailable.")
            return
        info = parse_engine_information(trt_file)
        assert info["plan"]["trtVersion"] == trt.__version__
        print(f"Plan header and TensorRT API agree on version {trt.__version__}")


if __name__ == "__main__":
    check_engine_loading()
    print("Finish")
