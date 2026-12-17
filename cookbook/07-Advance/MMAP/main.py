# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from cuda.bindings import runtime as cudart

WIDTH = 2048
ROWS = np.array([0, 17, 511, 2047])


def rss_kib():
    with Path("/proc/self/status").open() as status:
        for line in status:
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    raise RuntimeError("Process RSS unavailable")


def make_checkpoint(path):
    mapped = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(WIDTH, WIDTH))
    columns = np.arange(WIDTH)[None, :]
    for start in range(0, WIDTH, 128):
        rows = np.arange(start, start + 128)[:, None]
        mapped[start:start + 128] = (rows * 3 + columns * 5) % 13 - 6
    mapped.flush()


def cuda(result):
    status, *values = result
    if status != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(status)
    return values[0] if values else None


def load_and_copy(path, mode):
    cuda(cudart.cudaFree(0))  # Initialize CUDA before taking the RSS baseline.
    rss_before = rss_kib()
    values = np.load(path, mmap_mode="r" if mode == "mapped" else None, allow_pickle=False)
    rss_open = rss_kib()
    assert values.flags.c_contiguous
    assert isinstance(values, np.memmap) == (mode == "mapped")
    if mode == "mapped":
        assert not values.flags.writeable

    device = cuda(cudart.cudaMalloc(values.nbytes))
    rows = np.empty((len(ROWS), WIDTH), dtype=values.dtype)
    try:
        # The mapped host storage remains live through this synchronous transfer.
        cuda(cudart.cudaMemcpy(device, values.ctypes.data, values.nbytes,
                              cudart.cudaMemcpyKind.cudaMemcpyHostToDevice))
        rss_copied = rss_kib()
        for row, index in zip(rows, ROWS):
            cuda(cudart.cudaMemcpy(row.ctypes.data, device + int(index) * values.strides[0], row.nbytes,
                                  cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost))
    finally:
        cuda(cudart.cudaFree(device))

    expected = (ROWS[:, None] * 3 + np.arange(WIDTH)[None, :] * 5) % 13 - 6
    np.testing.assert_array_equal(rows, expected)
    print(f"{mode}: {values.nbytes} B copied to GPU; RSS delta on open {rss_open - rss_before} KiB, "
          f"after copy {rss_copied - rss_before} KiB; GPU rows verified", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--load", choices=("eager", "mapped"))
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.load:
        if args.checkpoint is None:
            parser.error("--load requires --checkpoint")
        load_and_copy(args.checkpoint, args.load)
        return

    with TemporaryDirectory(prefix="numpy_mmap_") as directory:
        path = Path(directory) / "weights.npy"
        make_checkpoint(path)
        for mode in ("eager", "mapped"):
            subprocess.run([sys.executable, __file__, "--load", mode, "--checkpoint", str(path)], check=True)


if __name__ == "__main__":
    main()
