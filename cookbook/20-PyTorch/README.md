# 20-PyTorch

本章以 PyTorch eager 为基线，比较图编译、部署、GPU 提交与 CPU 推理的开销。

低层 CUDA Graph 用法见 [CUDA Graph](../08-Advance/CudaGraph/README.md)。

## 示例

| 目录                                                   | 内容                                                                           |
| ------------------------------------------------------ | ------------------------------------------------------------------------------ |
| [AOTInductor](AOTInductor/README.md)                   | 导出动态 batch 模型，由独立 Python 进程和 LibTorch C++ 加载同一个 `.pt2` 包。  |
| [AttentionBackend](AttentionBackend/README.md)         | 比较不同序列长度与 causal mask 下的 Math 和 FlashAttention。                   |
| [CompileCache](CompileCache/README.md)                 | 比较新进程从空缓存启动和恢复编译缓存后的首调用。                               |
| [CompiledTraining](CompiledTraining/README.md)         | 对照 eager 和编译训练的 loss、梯度和参数更新。                                 |
| [CpuInference](CpuInference/README.md)                 | 比较固定线程数下的 CPU eager 和 Inductor 推理。                                |
| [CudaGraph](CudaGraph/README.md)                       | 手动 capture 和 replay，用同一静态输入缓冲区处理不同请求。                     |
| [DataDependentCompute](DataDependentCompute/README.md) | 编译依赖张量内容的变长计算，并用固定容量与有效长度实现 CUDA Graph replay。     |
| [Dynamo](Dynamo/README.md)                             | 捕获并检查 FX 图，对照编译 guard、symbolic trace 和 export。                   |
| [InferenceComparison](InferenceComparison/README.md)   | 对照 eager、torch.compile、AOTI 及其 CUDA Graph 路线。                         |
| [MultiStream](MultiStream/README.md)                   | 比较显式双流、单包和拆包 AOTI，以及外层 CUDA Graph 的延迟。                    |
| [PrecisionAndLayout](PrecisionAndLayout/README.md)     | 比较 channels_last、TF32 和 FP16 autocast。                                    |
| [Torch-TensorRT](Torch-TensorRT/README.md)             | 用 TensorRT 后端编译 PyTorch 模型，覆盖 Dynamo、动态形状、缓存和部署。         |
| [TorchAO](TorchAO/README.md)                           | 对照 BF16 和 INT8 weight-only 的参数分配量、误差与耗时。                       |
| [TorchCompile](TorchCompile/README.md)                 | 比较 eager 和三个 Inductor 模式，观察三种 `dynamic` 设置的重编译次数。         |
| [TorchScript](TorchScript/README.md)                   | 从磁盘加载 trace 和 script 归档，对照数据依赖分支。                            |
| [TritonKernel](TritonKernel/README.md)                 | 对照 ATen、Inductor 与手写 Triton，验证注册算子的全图编译。                    |
| [WeightedCustomOps](WeightedCustomOps/README.md)       | 把带参数的 Triton 与纯 CUDA 算子嵌入模型，验证梯度、导出、AOTI 与 CUDA Graph。 |

可在各示例目录执行 `python3 main.py`。从 cookbook 根目录用下面的命令运行全章测试。

```bash
python3 tests/run_tests.py --include '20-PyTorch/**'
```

共享模型和计时工具见 [utils.py](utils.py)。`TorchCompile` 和 `AOTInductor` 使用与 [`build_mnist_network_trt`](../tensorrt_cookbook/utils_network.py) 同结构的 MNIST CNN。输入为 `N×1×28×28`，输出为 10 类概率和 Top-1 标签。六路推理使用门控残差分类器。

## 工作流与测量

| 工作流                       | 执行机制                                                                              | 开销和约束                                                                                                                                                                                                                                                                                         |
| ---------------------------- | ------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| PyTorch eager                | Python 调度 ATen 运算和设备库。                                                       | 启动简单，便于调试。逐算子调度会产生提交开销，融合范围有限。                                                                                                                                                                                                                                       |
| `torch.compile` + Inductor   | Dynamo 按需捕获 Python 区域，Inductor 生成或调用内核。训练时 AOTAutograd 捕获反向图。 | 首调用和 guard 失配后的重编译有成本。动态维度可以减少重复编译，部分形状或算子仍会特化。[编译器总览](https://docs.pytorch.org/docs/stable/torch.compiler.html) · [重编译](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/compile/programming_model.recompilation.html)              |
| `torch.export` + AOTInductor | 声明输入约束，导出计算图并提前打包，运行进程加载产物。                                | 部署前完成编译，加载与首推仍有成本。需要验证输入约定、LibTorch、CUDA 与目标 GPU 的组合。[导出教程](https://docs.pytorch.org/tutorials/intermediate/torch_export_tutorial.html) · [AOTInductor 教程](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_aot_inductor.html) |
| CUDA Graph                   | 运行时录制 GPU 操作，随后复用提交序列。可以叠加在 eager、JIT 和 AOTI 上。             | 手动 replay 复用捕获时的地址。测量时单列 capture 和输入缓冲区拷贝的成本。[CUDA Graph 语义](https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-graphs) · [Inductor CUDAGraph Trees](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler_cudagraph_trees.html)      |

Graph break 会把执行切成编译区域和 Python 片段。Guard 失败会检查其他已有编译结果，必要时重新编译。`fullgraph=True` 可暴露断图，`TORCH_LOGS=graph_breaks,recompiles` 可查看原因。[编程模型](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/compile/programming_model.html)

测量时固定权重、输入、batch 和 dtype，先对照 eager。训练同时检查梯度与参数，低精度路线记录误差。分别报告首调用和预热后的稳态延迟。CUDA 端到端墙钟计时包含同步，纯 kernel 时间可用 CUDA events 或 profiler 核对。AOTI 另记导出、打包、加载与首推。对照时记录设备、PyTorch 版本、形状序列和缓存状态。[PyTorch Benchmark](https://docs.pytorch.org/docs/stable/benchmark_utils.html) · [编译性能分析](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler_profiling_torch_compile.html)

## 实测记录

2026-12-11，RTX PRO 5000（SM120）、AMD Ryzen 7 7800X3D、PyTorch `2.14.0a0+b2c75dd062.nv26.09`、CUDA 13.4。当时的 11 个 PyTorch 核心示例均通过统一回归，用时 278.30 秒。

### 混合模型六路推理对照

六路推理使用带 `4096 → 512 → 4096` 稠密瓶颈的门控残差网络，batch 16、FP32 和两个交替的 GPU 输入。所有 Top-1 均一致，profiler 在每条 CUDA Graph 路线各观测到一次 graph launch。

| 路径                       | 预置输入 p50 / p95 (ms) | 交替请求 p50 / p95 (ms) |
| -------------------------- | ----------------------: | ----------------------: |
| eager                      |           0.317 / 0.328 |           0.314 / 0.378 |
| eager + CUDA Graph         |           0.138 / 0.139 |           0.140 / 0.142 |
| torch.compile              |           0.114 / 0.124 |           0.113 / 0.124 |
| torch.compile + CUDA Graph |           0.126 / 0.135 |           0.124 / 0.132 |
| AOTI                       |           0.085 / 0.090 |           0.084 / 0.087 |
| AOTI + CUDA Graph          |           0.072 / 0.073 |           0.074 / 0.075 |

CUDA Graph 降低 eager 和 AOTI 的请求延迟，torch.compile 开启后本轮略慢。一次性编译、打包、加载和 capture 时间另见[六路日志](../tests/output-sm120/20-PyTorch/InferenceComparison/log-main.py.log)。

### 精度、量化、Triton 与 CPU

| 示例                 | 代表性结果                                                                                                                                                                              |
| -------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `PrecisionAndLayout` | 四条精度和布局路线完成测量，Top-1 一致，最大概率绝对差约 `2e-5`。[日志](../tests/output-sm120/20-PyTorch/PrecisionAndLayout/log-main.py.log)                                            |
| `TorchAO`            | BF16 与 INT8 的参数活跃分配分别为 32.01 和 16.03 MiB。INT8 相对 L2 误差约 0.5%，本配置下 INT8 两条路线耗时均高于 BF16。[日志](../tests/output-sm120/20-PyTorch/TorchAO/log-main.py.log) |
| `TritonKernel`       | ATen、Inductor 和手写 Triton 的结果通过对照，注册后的算子也通过全图编译校验。[日志](../tests/output-sm120/20-PyTorch/TritonKernel/log-main.py.log)                                      |
| `CpuInference`       | 4 线程下，eager 和 CPU Inductor 的稳态中位数分别为 2.436 和 1.468 ms。1 线程的结果及首调用耗时也已记录。[日志](../tests/output-sm120/20-PyTorch/CpuInference/log-main.py.log)           |

### 手动 CUDA Graph、Attention、缓存与训练

该轮四个用例通过，用时 36.57 秒。CudaGraph 和 CompileCache 在加入稠密瓶颈前测量，混合模型的复验输出也已单独保留。

| 示例               | 结果                                                                                                                                                                                                                                                                                                     |
| ------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `CudaGraph`        | 两个输入复用同一张图，Top-1 均通过。Capture 为 1.037 ms，100 次 replay 合计 8.877 ms，输入缓冲区已预先填充。[日志](../tests/output-sm120/20-PyTorch/CudaGraph/log-main.py.log) · [混合模型](../tests/output-sm120/20-PyTorch/CudaGraph/log-main.py.hybrid.log)                                           |
| `AttentionBackend` | 两种长度和两种 mask 设置均通过。序列 512、有 causal mask 时，Math 和 FlashAttention 的 30 次调用合计分别为 4.968 ms 和 0.596 ms。[日志](../tests/output-sm120/20-PyTorch/AttentionBackend/log-main.py.log)                                                                                               |
| `CompileCache`     | 冷进程的编译和首调用合计 3752.476 ms。新进程恢复缓存耗时 53.325 ms，随后编译和首调用合计 2260.954 ms，Inductor 与 AOTAutograd 的缓存各命中一次。[日志](../tests/output-sm120/20-PyTorch/CompileCache/log-main.py.log) · [混合模型](../tests/output-sm120/20-PyTorch/CompileCache/log-main.py.hybrid.log) |
| `CompiledTraining` | 首末步 loss、末步梯度和参数通过对照。预热后 20 步在 eager 下耗时 6.996 ms，在编译路径下耗时 8.046 ms。[日志](../tests/output-sm120/20-PyTorch/CompiledTraining/log-main.py.log)                                                                                                                          |

### MNIST 的编译与部署记录

固定 batch 和部署数据来自当时的 3 个用例，统一 runner 用时 72.11 秒。

#### TorchCompile

固定 batch 16。首调用在 CUDA 上下文初始化并完成一次 eager 参考计算之后测量，每个模式使用独立进程和新建的本地编译缓存。

| 模式               | 首调用 (ms) | 稳态同步延迟 p50 (ms) | CUDA kernel 事件 | 峰值 PyTorch 分配 (MiB) |
| ------------------ | ----------: | --------------------: | ---------------: | ----------------------: |
| eager              |       0.248 |                 0.127 |               17 |                   50.97 |
| Inductor `default` |    3330.110 |                 0.162 |               11 |                  143.82 |
| `reduce-overhead`  |    3268.824 |                 0.153 |               12 |                  140.69 |
| `max-autotune`     |   11833.523 |                 0.159 |               12 |                  153.05 |

默认模式把 kernel 事件从 17 个降到 11 个。此次 batch 16 的同步单请求测量中，eager 的稳态延迟最低，
`reduce-overhead` 在三个编译模式中最低。参见 [MNIST CNN 日志](../tests/output-sm120/20-PyTorch/TorchCompile/log-main.py.mnist.log)
和 [原 MLP 日志](../tests/output-sm120/20-PyTorch/TorchCompile/log-main.py.log)。

#### 动态形状

`TorchCompile` 在同一 batch 序列 `4, 8, 4, 12, 8, 16` 上对比 `dynamic=False`、`None` 和 `True` 的累计编译次数。
在上述 SM120 环境复验，三种配置分别编译 4、2、1 次，每次推理均通过 eager 对照。
此前显式标记 batch 范围的测量保存在[历史日志](../tests/output-sm120/20-PyTorch/GraphBreakAndDynamicShape/log-main.py.mnist.log)。

#### AOTInductor

该阶段的历史部署记录覆盖 batch 2、7、16。

导出耗时 632.5 ms，编译打包耗时 11.34 s，包大小 14592.6 KiB。Python 和 C++ 加载同一包，
三档 batch 均通过概率和标签校验，此次运行还验证了 batch 17 的上限 guard。

| 进程         | 包加载 (ms) | 首次推理 batch 2 (ms) | 下一次 batch 7 (ms) | 下一次 batch 16 (ms) |
| ------------ | ----------: | --------------------: | ------------------: | -------------------: |
| Python       |     657.975 |               162.757 |               0.349 |                0.270 |
| LibTorch C++ |       7.757 |               135.656 |               0.353 |                0.244 |

加载计时前已初始化 CUDA。这组数值说明编译可以移到部署前，两个进程的首次推理仍有明显开销。
各 batch 只测一次，后两次读数用于展示执行顺序。参见 [部署日志](../tests/output-sm120/20-PyTorch/AOTInductor/log-main.py.mnist.log)。

### 纯逐元素门控残差原型的历史测量

原型用六层逐元素门控残差块处理形状为 `[16, width]` 的输入，最后接一个 10 类线性层并取 Top-1。
这类连续的逐元素运算给 Inductor 留出了跨层融合空间，可减少 CUDA kernel 启动和中间张量的显存读写。
增加注意力和 FFN 层会增加由设备库执行的矩阵乘法，能否获益更多取决于这些调用之间的可融合运算。
参见 [PyTorch 性能调优指南](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html#fuse-operations)。

原型使用固定种子的 FP32 输入与权重。
各 JIT 模式独立进程启动并使用新的本地编译缓存。预热 20 次后测量 60 次同步推理。
AOTInductor 单独启动进程，使用新的本地编译缓存，在该进程中导出、打包并用 Python 加载后，以相同口径测量。
各路径均与 eager 的 Top-1 逐样本精确一致。

| 模式                  | 宽度 4096 p50 (ms) | 宽度 16384 p50 (ms) | 每次推理的 CUDA kernel 事件 |
| --------------------- | -----------------: | ------------------: | --------------------------: |
| eager                 |              0.274 |               0.329 |                          68 |
| Inductor `default`    |              0.066 |               0.120 |                           3 |
| `reduce-overhead`     |              0.082 |               0.139 |                           4 |
| `max-autotune`        |              0.081 |               0.139 |                           4 |
| AOTInductor（Python） |              0.045 |               0.098 |                           3 |

三个 JIT 模式的冷缓存首调用约为 3.1–5.4 秒，AOTInductor 在两种宽度上的导出和打包分别约 43.0 秒和 42.8 秒。

## 后续方向

- 反复出现的模型块可研究局部编译。`torch.compile(...).aot_compile(...)` 是实验性 Python 路线，可单独比较它的提前编译、加载和首调用成本。导出程序与 AOTI 包都可使用 `.pt2` 扩展名，分别由对应的加载器处理。[Regional Compilation](https://docs.pytorch.org/tutorials/recipes/regional_compilation.html) · [提前编译 Python callable](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_aot_compile.html)
- Attention 可扩展到 FlexAttention 的滑窗和块掩码。数据输入可比较 `no_grad()` 和 `inference_mode()` 的开销，并测量 pinned memory 与非阻塞 H2D 下的端到端吞吐。[FlexAttention](https://docs.pytorch.org/docs/main/nn.attention.flex_attention.html) · [Pinned memory 与 non-blocking 拷贝](https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html)
- 外部运行时可用同一 eager 输出作为基准。服务端可比较 ONNX Runtime CUDA EP，端侧可比较 ExecuTorch XNNPACK。[PyTorch ONNX 导出](https://docs.pytorch.org/docs/stable/onnx.html) · [ONNX Runtime CUDA EP](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html) · [ExecuTorch XNNPACK](https://docs.pytorch.org/executorch/stable/backends/xnnpack/xnnpack-overview.html)
