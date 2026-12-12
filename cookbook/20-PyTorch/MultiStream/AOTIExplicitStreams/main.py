# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import AOTI_STREAM_CONFIGS, BATCH_SIZES, benchmark, build_package, load_package, make_explicit_model, make_workload, print_environment, print_workload


@torch.inference_mode()
def main():
    print_environment()
    with TemporaryDirectory(prefix="cookbook-aoti-explicit-streams-") as directory:
        for batch in BATCH_SIZES:
            print_workload(batch)
            model, inputs = make_workload(batch)
            serial_path = Path(directory) / f"serial-{batch}.pt2"
            build_package(model, inputs[0], serial_path, inductor_configs=AOTI_STREAM_CONFIGS)
            parallel_path = Path(directory) / f"two-streams-{batch}.pt2"
            build_package(make_explicit_model(model), inputs[0], parallel_path, inductor_configs=AOTI_STREAM_CONFIGS)
            serial = load_package(serial_path)
            parallel = load_package(parallel_path)
            benchmark(model, inputs, {"AOTI serial": serial, "AOTI explicit streams": parallel}, "AOTI serial")
    print("Finish")


if __name__ == "__main__":
    main()
