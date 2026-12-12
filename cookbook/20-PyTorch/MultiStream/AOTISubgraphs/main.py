# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import BATCH_SIZES, GraphReplay, RunBranches, benchmark, build_package, load_package, make_workload, print_environment, print_workload, time_block


@torch.inference_mode()
def main():
    print_environment()
    with TemporaryDirectory(prefix="cookbook-aoti-subgraphs-") as directory:
        for batch in BATCH_SIZES:
            print_workload(batch)
            model, inputs = make_workload(batch)
            directory_path = Path(directory)
            full_path = directory_path / f"full-{batch}.pt2"
            left_path = directory_path / f"left-{batch}.pt2"
            right_path = directory_path / f"right-{batch}.pt2"
            build_package(model, inputs[0], full_path)
            build_package(model.left, inputs[0], left_path)
            build_package(model.right, inputs[0], right_path)
            full = load_package(full_path)
            left = load_package(left_path)
            right = load_package(right_path)
            serial = RunBranches(left, right, parallel=False)
            parallel = RunBranches(left, right, parallel=True)
            capture_full = load_package(full_path)
            serial_capture = RunBranches(load_package(left_path), load_package(right_path), parallel=False)
            parallel_capture = RunBranches(load_package(left_path), load_package(right_path), parallel=True)
            with time_block("Prepare full, split serial and split parallel CUDA Graphs"):
                full_replay = GraphReplay(capture_full, inputs[0])
                serial_replay = GraphReplay(serial_capture, inputs[0])
                parallel_replay = GraphReplay(parallel_capture, inputs[0])
            benchmark(
                model,
                inputs,
                {
                    "AOTI full": full,
                    "AOTI split serial": serial,
                    "AOTI split parallel": parallel,
                    "AOTI full replay": full_replay,
                    "AOTI split serial replay": serial_replay,
                    "AOTI split parallel replay": parallel_replay,
                },
                "AOTI full",
            )
    print("Finish")


if __name__ == "__main__":
    main()
