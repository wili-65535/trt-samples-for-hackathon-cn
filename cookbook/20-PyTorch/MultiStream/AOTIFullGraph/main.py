# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import BATCH_SIZES, GraphReplay, benchmark, build_package, load_package, make_workload, print_environment, print_workload, time_block


@torch.inference_mode()
def main():
    print_environment()
    with TemporaryDirectory(prefix="cookbook-aoti-full-") as directory:
        for batch in BATCH_SIZES:
            print_workload(batch)
            model, inputs = make_workload(batch)
            package = Path(directory) / f"full-{batch}.pt2"
            build_package(model, inputs[0], package)
            loaded = load_package(package)
            capture_loader = load_package(package)
            with time_block("Prepare full CUDA Graph"):
                replay = GraphReplay(capture_loader, inputs[0])
            benchmark(
                model,
                inputs,
                {"Eager serial": model, "AOTI full graph": loaded, "AOTI full graph + CUDA Graph": replay},
                "AOTI full graph",
            )
    print("Finish")


if __name__ == "__main__":
    main()
