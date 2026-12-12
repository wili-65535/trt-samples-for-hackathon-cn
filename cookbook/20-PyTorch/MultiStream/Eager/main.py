# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import BATCH_SIZES, RunBranches, benchmark, make_workload, print_environment, print_workload


@torch.inference_mode()
def main():
    print_environment()
    for batch in BATCH_SIZES:
        print_workload(batch)
        model, inputs = make_workload(batch)
        parallel = RunBranches(model.left, model.right, parallel=True)
        benchmark(model, inputs, {"Eager serial": model, "Eager two streams": parallel}, "Eager serial")
    print("Finish")


if __name__ == "__main__":
    main()
