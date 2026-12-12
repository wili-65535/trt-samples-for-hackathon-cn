# Torch-TensorRT 辅助流

Torch-TensorRT 可以在构建时把 `max_aux_streams` 传给 TensorRT 的 `IBuilderConfig`。例如给 `torch_tensorrt.dynamo.compile(exported, arg_inputs=[x], max_aux_streams=2)` 传参。采用 JIT 入口时，可通过 `torch.compile(model, backend="torch_tensorrt", options={"max_aux_streams": 2})` 传给 TensorRT 后端。 [Torch-TensorRT 编译设置](https://docs.pytorch.org/TensorRT/user_guide/compilation/compilation_settings.html) · [torch.compile 后端选项](https://docs.pytorch.org/TensorRT/dynamo/torch_compile.html)

`0` 强制引擎单流。正值是每个引擎允许的辅助流上限，主流单独计算。默认 `None` 沿用 TensorRT 自身的策略。TensorRT builder 按层依赖和性能估算决定实际使用多少条，可能低于设定值。有多条流时，TensorRT 会在 enqueue 的入口和出口安排辅助流与主流的同步，使用者仍在主流等待整次推理。辅助流可能限制激活内存复用。它的调度范围是单个 TensorRT 引擎，Torch-TensorRT 把模型分成多个引擎或回退段时，应分别检查各引擎。 [TensorRT 单次推理多流](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/optimization.html#within-inference-multi-streaming)

在本目录执行 `python3 main.py`。程序使用 [MultiStream](../../MultiStream/README.md) 的合成双分支模型，以 FP16 强类型输入从同一导出图分别构建上限为 0 和 2 的 TensorRT 引擎。使用公开的 `convert_exported_program_to_serialized_trt_engine` 获取 engine bytes，反序列化后直接读取 `engine.num_aux_streams` 和 `engine.device_memory_size_v2`，并验证两组请求的数值与延迟。 [Torch-TensorRT 原始引擎 API](https://docs.pytorch.org/TensorRT/py_api/dynamo.html)

## SM120 实测

RTX PRO 5000（SM120）、Torch-TensorRT `2.14.0a0`、TensorRT `11.3.0.99`。两档 batch 的输出均通过对照，FP16 校验使用 `atol=1e-2`、`rtol=5e-3`。

| Batch | 辅助流上限 | 引擎实际辅助流 | Context 设备内存 (KiB) | 请求 p50 / p95 (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 0 | 0 | 82 | 0.035 / 0.040 |
| 16 | 2 | 1 | 146 | 0.038 / 0.046 |
| 1024 | 0 | 0 | 5122 | 0.064 / 0.068 |
| 1024 | 2 | 1 | 9218 | 0.068 / 0.070 |

两档 batch 允许 2 条辅助流时，builder 实际都选了 1 条。结合延迟与 context 内存读数一起判断配置是否划算。 [SM120 测试日志](../../../tests/output-sm120/20-PyTorch/Torch-TensorRT/AuxStreams/log-main.py.log)
