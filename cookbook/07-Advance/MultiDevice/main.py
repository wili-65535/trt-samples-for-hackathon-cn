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

import argparse

import numpy as np
import tensorrt as trt
import torch
from tensorrt_cookbook import TRTWrapperV1, case_mark

@case_mark
def case_plan_sharing():
    data = np.arange(60, dtype=np.float32).reshape(1, 3, 4, 5)
    weights = np.ones((1, 3, 5, 4), dtype=np.float32)
    expected = data @ weights
    logger = trt.Logger(trt.Logger.WARNING)
    with torch.cuda.device(0):
        builder = TRTWrapperV1(logger=logger)
        x = builder.network.add_input("x", trt.float32, data.shape)
        w = builder.network.add_constant(weights.shape, weights).get_output(0)
        operation = trt.MatrixOperation.NONE
        y = builder.network.add_matrix_multiply(x, operation, w, operation).get_output(0)
        y.name = "y"
        assert builder.build([y])
        plan = bytes(builder.engine_bytes)
        del builder

    for device in (0, 1):
        with torch.cuda.device(device):
            runner = TRTWrapperV1(logger=logger)
            runner.engine_bytes = plan
            stream = torch.cuda.Stream()
            runner.setup({"x": data}, b_print_io=False)
            runner.infer(b_print_io=False, stream=stream.cuda_stream)
            np.testing.assert_array_equal(runner.buffer["y"][0], expected)
            del runner
            print(f"GPU {device}: a separate engine loaded from the same plan bytes")


@case_mark
def case_mlp(graph=False):
    from mlp import run_mlp

    run_mlp(graph)


@case_mark
def case_buffer_transfer():
    from buffer_transfer import run_buffer_transfer

    run_buffer_transfer()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case", nargs="?", choices=("PlanSharing", "MLP", "BufferTransfer"))
    parser.add_argument("--graph", action="store_true", help="also capture and replay the MLP collective")
    args = parser.parse_args()
    if args.case not in (None, "MLP") and args.graph:
        parser.error("--graph applies to MLP")
    devices = torch.cuda.device_count()
    if devices == 0:
        print("Skip: a visible CUDA device is required")
        return
    if args.case in (None, "PlanSharing", "MLP"):
        if devices < 2:
            print("Skip PlanSharing and MLP: two visible CUDA devices are required")
        else:
            if args.case in (None, "PlanSharing"):
                case_plan_sharing()
            if args.case in (None, "MLP"):
                case_mlp(args.graph)
    if args.case in (None, "BufferTransfer"):
        case_buffer_transfer()
    print("Finish")


if __name__ == "__main__":
    main()
