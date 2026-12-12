# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import BATCH_SIZES, benchmark, make_explicit_model, make_workload, print_environment, print_workload


@torch.inference_mode()
def main():
    print_environment()
    for batch in BATCH_SIZES:
        print_workload(batch)
        model, inputs = make_workload(batch)
        explicit = make_explicit_model(model)
        options = {"triton.cudagraphs": False}
        serial = torch.compile(model, fullgraph=True, dynamic=False, options=options)
        parallel = torch.compile(explicit, fullgraph=True, dynamic=False, options=options)
        benchmark(model, inputs, {"Compile serial": serial, "Compile two streams": parallel}, "Compile serial")
    print("Finish")


if __name__ == "__main__":
    main()
