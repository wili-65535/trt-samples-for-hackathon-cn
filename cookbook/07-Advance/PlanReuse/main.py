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

from hashlib import sha256
import inspect
import json
from pathlib import Path

import numpy as np
import tensorrt as trt
from cuda.bindings import runtime as cudart
from tensorrt_cookbook import TRTWrapperV1, build_mnist_network_trt, cookbook_path

OUTPUT = Path(__file__).resolve().parent / "output"
WEIGHTS = cookbook_path("00-Data", "model", "model-trained.npz")
MNIST_SHAPE = (1, 28, 28)


def digest(data):
    return sha256(data).hexdigest()


def load_or_build(runtime, bounds, device, trained):
    key = {
        "network": digest(inspect.getsource(build_mnist_network_trt).encode()),
        "weights": digest(WEIGHTS.read_bytes()) if trained else {"seed": 0, "numpy": np.__version__},
        "profile": list(bounds),
        "tensorrt": trt.__version__,
        "device": device,
        "tf32": False,
    }
    plan_path, manifest_path = OUTPUT / "model.plan", OUTPUT / "manifest.json"
    try:
        plan = plan_path.read_bytes()
        manifest = json.loads(manifest_path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        manifest = None
    if manifest is not None and manifest == {"build": key, "plan_sha256": digest(plan)}:
        engine = runtime.deserialize_cuda_engine(plan)
        if engine is not None:
            return engine, True

    tw = TRTWrapperV1(logger=trt.Logger.WARNING)
    outputs = build_mnist_network_trt(tw, is_load_weight=trained, rng=np.random.default_rng(0))
    tw.profile.set_shape("x", *((batch, *MNIST_SHAPE) for batch in bounds))
    tw.builder_config.clear_flag(trt.BuilderFlag.TF32)
    if not tw.build(outputs):
        raise RuntimeError("MNIST build failed")
    plan = bytes(tw.engine_bytes)
    engine = runtime.deserialize_cuda_engine(plan)
    if engine is None:
        raise RuntimeError("Fresh MNIST plan did not deserialize")
    plan_path.write_bytes(plan)
    manifest_path.write_text(json.dumps({"build": key, "plan_sha256": digest(plan)}, indent=2) + "\n")
    return engine, False


def main():
    OUTPUT.mkdir(exist_ok=True)
    for name in ("model.plan", "manifest.json"):
        (OUTPUT / name).unlink(missing_ok=True)
    status, index = cudart.cudaGetDevice()
    assert status == cudart.cudaError_t.cudaSuccess
    status, props = cudart.cudaGetDeviceProperties(index)
    assert status == cudart.cudaError_t.cudaSuccess
    device = f"{props.name.decode()} (SM{props.major}{props.minor})"
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    data = {"x": np.load(cookbook_path("00-Data", "data", "InferenceData.npy"))}
    reference = None
    for label, trained, bounds, want_hit in (
        ("first build", True, (1, 2, 4), False),
        ("same inputs", True, (1, 2, 4), True),
        ("weights changed", False, (1, 2, 4), False),
        ("profile changed", False, (1, 2, 6), False),
        ("plan checksum mismatch", False, (1, 2, 6), False),
    ):
        if label == "plan checksum mismatch":
            (OUTPUT / "model.plan").write_bytes(b"partial write")
        engine, hit = load_or_build(runtime, bounds, device, trained)
        assert hit == want_hit, label
        tw = TRTWrapperV1(logger=logger, trt_file=OUTPUT / "model.plan")
        tw.runtime, tw.engine = runtime, engine
        tw.setup(data, b_print_io=False)
        tw.infer(b_print_io=False)
        probabilities, top1 = tw.buffer["y"][0], tw.buffer["z"][0]
        np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-6)
        np.testing.assert_array_equal(top1[:, 0], probabilities.argmax(axis=1))
        if reference is not None and (hit or not trained and label != "weights changed"):
            np.testing.assert_allclose(probabilities, reference, atol=1e-5, rtol=1e-4)
        reference = probabilities.copy()
        print(f"{label}: {'HIT' if hit else 'REBUILT'}, MNIST top1={top1.item()}")


if __name__ == "__main__":
    main()
