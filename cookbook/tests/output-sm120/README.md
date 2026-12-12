# RTX PRO 5000 test sweep

The 2026-12-10 default runner selected 260 examples on one NVIDIA RTX PRO 5000 Blackwell (SM120).
It reported 256 passed, 4 failed, and 0 runner-level skips in 7,499.60 seconds. TensorRT was
11.3.0.99, CUDA Toolkit was 13.4, and TensorRT-RTX was 1.7.1.116. The run started from
`4ab69af5` with the shared model and dataset inputs available. See the [runner output](runner.log),
[JSON summary](summary.json), and [environment](environment.log).

## Runner failures

| Example | Observed result |
| --- | --- |
| [BuilderFlag](02-API/BuilderFlag/log-main.py.log) | The build succeeded. Excluding the lean runtime left the plan 10,712 B larger than the baseline, which exceeded the 4,096 B assertion tolerance. |
| [pyTorch-ModelOptimizer-ONNX-TensorRT](03-Workflow/pyTorch-ModelOptimizer-ONNX-TensorRT/log-main.py.log) | With ModelOptimizer 0.46.0, both exports had two `Cast` nodes. The sensitivity test expected the low-threshold export to have more. |
| [ContextParallelism](08-Advance/ContextParallelism/log-sweep.py.log) | The [main example](08-Advance/ContextParallelism/log-main.py.log) skipped on one GPU. The sweep then failed when it read the missing `data-result.json`. |
| [DeployTimeRuntimeConfig](10-TensorRT-RTX/08-DeployTimeRuntimeConfig/log-main.py.log) | The default and current-device builds succeeded. TensorRT-RTX rejected the FP32 GEMM for the requested SM75 cross-target, and the script tried to hash the missing plan. |

After the assertion fixes, both [BuilderFlag](02-API/BuilderFlag/log-main.py.fixed.log) and
[ModelOptimizer](03-Workflow/pyTorch-ModelOptimizer-ONNX-TensorRT/log-main.py.fixed.log) passed in a
targeted runner invocation on the same GPU. The
[ModelOptimizer replay](03-Workflow/pyTorch-ModelOptimizer-ONNX-TensorRT/log-node-sensitivity.original-onnx.log)
also passed with the FP32 ONNX from the original failure and two Casts at each threshold.

## Functionality skipped inside passing examples

| Example | Observed result |
| --- | --- |
| [MoE](02-API/Layer/MoE/log-main.py.log) | TensorRT rejected both engine builds because SM12.x is unsupported by this layer in 11.3. The script printed API information and exited successfully. |
| [DistCollective](02-API/Layer/DistCollective/log-main.py.log) | The collective operation requires two visible GPUs. |
| [DLAStandalone](04-Feature/DLAStandalone/log-main.py.log) | The test found no DLA core. |
| [Torch-TensorRT DistributedInference](06-DLFrameworkTRT/Torch-TensorRT/DistributedInference/log-main.py.log) | The single-GPU part ran. The multi-GPU part requires at least two GPUs. |
| [MultiDevice Python](08-Advance/MultiDevice/log-main.py.log) and [C++](08-Advance/MultiDevice/C++/log-main.exe.log) | Both paths require two visible GPUs. |
| [MultiTask](08-Advance/MultiTask/log-main.py.log) | The single-GPU paths ran. The GPU-pinned multi-device configuration requires two GPUs. |

The [NetworkAsOnnxLike log](07-Tool/Polygraphy/More/11-NetworkAsOnnxLike/log-main.py.log) also
shows an input-dependent skip. The comparison requires `example.onnx`, which `08-Advance/Subgraph`
generates later in the default order. The comparison completed on SM120 in a
[separate run with that input](07-Tool/Polygraphy/More/11-NetworkAsOnnxLike/log-main.py.with-subgraph.log).
