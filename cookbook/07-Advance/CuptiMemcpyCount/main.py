# Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES.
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
import shutil
import subprocess

import tensorrt as trt
from tensorrt_cookbook import TRTWrapperV1

DIRECTORY = Path(__file__).resolve().parent
OUTPUT = DIRECTORY / "output"


def main():
    if OUTPUT.exists():
        shutil.rmtree(OUTPUT)
    OUTPUT.mkdir()
    plan = OUTPUT / "relu.plan"

    tw = TRTWrapperV1(logger=trt.Logger.WARNING)
    x = tw.network.add_input("x", trt.float32, (256,))
    y = tw.network.add_activation(x, trt.ActivationType.RELU).get_output(0)
    y.name = "y"
    if not tw.build([y]) or not tw.serialize_engine(plan):
        raise RuntimeError("Could not save the ReLU engine")

    subprocess.run(["cmake", "-S", DIRECTORY, "-B", OUTPUT], check=True)
    subprocess.run(["cmake", "--build", OUTPUT, "--parallel"], check=True)
    subprocess.run([OUTPUT / "cupti_memcpy", plan], check=True)


if __name__ == "__main__":
    main()
