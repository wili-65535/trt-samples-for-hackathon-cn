# RTX PRO 5000 test sweep

## 2026-12-17 full dual-GPU sweep

This run started from `b3d924aa` with the pending Cookbook changes on two NVIDIA RTX PRO 5000
Blackwell GPUs (SM120). It used TensorRT 11.3.0.99, CUDA Toolkit 13.4.59, driver 620.75, and
TensorRT-RTX 1.7.1.116. The default runner selected **293 examples** and initially reported
**287 passed, 6 failed, and 0 runner-level skips** in 6,537.27 seconds. See the
[environment](environment.log), [runner output](runner.log),
[JSON summary](summary.json), and
[selected cases](cases.txt).

All six initial failures passed targeted retests after the fixes, giving **293 of 293 examples
with a passing result** across the initial run and retests.

| Example | First run | Targeted retest |
| --- | --- | --- |
| TritonAOTPlugin | [Failure](04-Plugin/TritonAOTPlugin/log-main.py.log) while cleaning a mapped shared library on NFS. | [Passed](retry-triton-aot/04-Plugin/TritonAOTPlugin/log-main.py.log) after moving the shared-library ABI probe to a child process. |
| NetworkSerialization | [Failure](05-Tool/NetworkSerialization/log-main.py.log) while cleaning mapped ONNX external weights. | [Passed](retry-network-serialization-fp32/05-Tool/NetworkSerialization/log-main.py.log) after keeping the weights through the build and disabling TF32 for the exact FP32 comparison. All 49 outputs matched elementwise. |
| nvtriPy | [Failure](05-Tool/nvtriPy/log-main.py.log) from the old path embedded in a relocated virtual environment's `pip` launcher. | [Passed](retry-nvtripy/05-Tool/nvtriPy/log-main.py.log) using `python -m pip` from that environment. |
| DeployTimeRuntimeConfig | [Failure](11-TensorRT-RTX/08-DeployTimeRuntimeConfig/log-main.py.log) when loading an existing plan. The plan used serialization version 98 and the runtime expected 100. | [Passed](retry-rtx-deploy-runtime-targets/11-TensorRT-RTX/08-DeployTimeRuntimeConfig/log-main.py.log) with a freshly built plan. The probe reports the rejected SM75 FP32 build and the identical plans for `CURRENT` and `SM120`. |
| AttentionBackend | [Failure](20-PyTorch/AttentionBackend/log-main.py.log) before the math baseline due to an undefined backend map. | [Passed](retry-attention-backend/20-PyTorch/AttentionBackend/log-main.py.log). The four tested input configurations all ran and compared Flash, Efficient, and cuDNN attention against the math baseline. |
| MultiStream | [Failure](20-PyTorch/MultiStream/log-main.py.log) while constructing the explicit-stream model. | [Passed](retry-pytorch-multistream-probabilities/20-PyTorch/MultiStream/log-main.py.log) after wiring both models to the same towers and selecting the probabilities before concatenation. All 11 execution paths passed for batch sizes 1 and 16, and both runner pool sizes also passed. |

[NetworkSerialization pytest](network-serialization-pytest.log) separately
reported **131 passed and 16 skipped**. Both
[Graphviz follow-up cases](graphviz-follow-up/summary.json) passed and produced
SVG output.

The [ContextParallelism sweep](07-Advance/ContextParallelism/log-sweep.py.log)
completed all six lengths. The [MoE workflow](07-Advance/MoE/log-main.py.log)
checked single- and dual-GPU paths with routed and shared experts. TensorRT 11.3 reported that its
fused `IMoELayer` was unavailable on SM120. The
[DLAStandalone log](03-Feature/DLAStandalone/log-main.py.log) records zero DLA
cores. The default selection excludes the separately gated TensorFlow, JAX, MindSpore, and
PaddlePaddle cases.
