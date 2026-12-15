# TorchCompile 与 AOTInductor

在 batch 1、2、4、8、16 上对比 eager、Inductor 默认模式、`reduce-overhead` 和 `max-autotune`。
同一次运行还会验证动态形状、AOTInductor 的 Python 和 C++ 部署、手动 CUDA Graph 与 CPU 推理，
最后用一个独立小模型演示已弃用的 TorchScript。

各路共用 [MnistGatedGemm](../utils.py)。两层 MNIST 卷积为每张图生成 49 个空间 token，投影到宽度
1024，然后经过六层门控残差块、宽度 512 的瓶颈和 `1024 → 2048 → 1024` FFN。
FFN 的扩张权重含 rank 64 的固定低秩适配器，供 freezing 在编译时折叠。权重和输入用 BF16，
分类概率用 FP32 输出。对照 eager 时，Top-1 必须完全一致，概率使用 `rtol=0.03, atol=0.005`。

```bash
python3 main.py
```

## 四种模式对比

| 对比项             | `eager`                                                 | `default`                                                         | `reduce-overhead`                                                                             | `max-autotune`                                                                |
| ------------------ | ------------------------------------------------------- | ----------------------------------------------------------------- | --------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| 执行方式           | 直接调用 PyTorch 模型，逐算子分派。                     | Dynamo 捕获计算图，Inductor 做图优化、算子融合和代码生成。        | 走同一套编译流程，额外尝试用 CUDA Graph 重放 GPU 工作。                                       | 走同一套编译流程，在可调优的算子上扩大 kernel 候选搜索，同时尝试 CUDA Graph。 |
| CUDA Graph         | 关闭。                                                  | 默认关闭。                                                        | 默认启用自动捕获。                                                                            | GPU 上默认启用自动捕获。                                                      |
| 算子调优           | 由 PyTorch 算子后端选择实现。                           | 使用 Inductor 默认的 kernel 选择策略。                            | 使用 Inductor 默认的 kernel 选择策略。                                                        | 对可调优的算子（如部分矩阵乘法和卷积）试跑候选实现，选择较快的配置。          |
| 首次调用与预热     | 无图编译开销。范例计时前已经运行过一次 eager 参考前向。 | 首次调用可能包含捕获、编译及生成的 kernel 首次执行开销。          | 除编译外，预热阶段还可能发生 CUDA Graph 捕获和缓冲区准备。                                    | 通常编译和调优耗时最多，预热阶段还可能发生 CUDA Graph 捕获。                  |
| 稳态延迟受什么影响 | 受逐算子分派、kernel 启动和 GPU 计算耗时影响。          | 融合可减少 kernel 和中间数据读写，主机仍需提交编译后的 GPU 工作。 | 捕获成功后，重放可减少逐次提交 kernel 的主机开销，小 batch 或短 kernel 较多的模型更容易受益。 | 捕获成功后可减少主机提交开销，也可能因选到更快的 kernel 而缩短 GPU 计算时间。 |
| 显存考虑           | 作为基准。                                              | 融合和缓冲区规划会改变中间张量的分配。                            | CUDA Graph 可能保留重放所需的缓冲区，增加常驻显存。                                           | 捕获后也可能保留重放缓冲区，kernel 调优期间可能临时占用额外工作区。           |
| 适用场景           | 调试、做正确性基准、调用次数少。                        | 先评估图编译和融合是否值得，兼顾首次编译与稳态收益。              | 固定形状反复推理，且主机分派或 kernel 启动占比较大。                                          | 推理次数足以摊销调优成本，且热点算子的 kernel 选择会影响稳态性能。            |

三种编译模式在本例中都用 `fullgraph=True, dynamic=False`。`fullgraph=True` 要求 Dynamo
把模型捕获成一张计算图，遇到 graph break 会报错。CUDA Graph 则记录 GPU 提交并重放。
自动捕获能否成功取决于模型和输入，例如输入原地修改可能使 Inductor 跳过捕获。
可用 `TORCH_LOGS=perf_hints` 查看跳过原因。若要单独评估 CUDA Graph 对
`max-autotune` 的贡献，可额外对照 `max-autotune-no-cudagraphs`。

## 各 batch 的稳态延迟

以下是 NVIDIA RTX PRO 5000 Blackwell（SM120）单卡、PyTorch
`2.14.0a0+b2c75dd062.nv26.09`、CUDA 13.4 的一次实测。单位为 **ms/次**，数值为稳态 P50。

| Batch | Eager | JIT default | JIT reduce-overhead | JIT max-autotune | AOTI Python | AOTI C++ |
| ----: | ----: | ----------: | ------------------: | ---------------: | ----------: | -------: |
|     1 | 0.530 |       0.227 |               0.117 |            0.115 |       0.123 |    0.082 |
|     2 | 0.740 |       0.284 |               0.140 |            0.130 |       0.142 |    0.094 |
|     4 | 0.710 |       0.258 |               0.136 |            0.135 |       0.114 |    0.082 |
|     8 | 0.720 |       0.263 |               0.150 |            0.152 |       0.126 |    0.093 |
|    16 | 0.711 |       0.255 |               0.173 |            0.169 |       0.152 |    0.118 |

每条路线按 batch 1、2、4、8、16 的顺序运行。输入已在 GPU 上。每个 batch 先记录一次首次调用并核对输出，
再用相同形状预热 10 次，最后采集 30 次同步调用并取中位数。计时包括主机调用和等待本次 GPU 工作完成，
输入准备、CPU/GPU 数据搬运、输出校验及包加载都在计时块外。

- **JIT** 每个模式使用独立进程和新建的 Inductor、Triton 本地缓存。三种模式都用 `dynamic=False`，
  此次每个未见 batch 的首次调用都生成一个新图。预热也给启用 CUDA Graph 的路径留出捕获机会。
  脚本检查首调用之后的预热和采样阶段没有生成新图。各 batch 共享同一模式进程，
  因此前一个形状已完成的运行时初始化可能被后一个形状复用。
- **AOTI** 用 `freezing + max_autotune` 把 batch 1–16 的动态模型编译一次。Python 和 C++ 进程
  各自以单线程模式加载同一个包，切换 batch 时由已编译的包处理。日志单独报告导出、打包和加载耗时。
- **首调用与稳态** 本次 JIT `max-autotune` 的逐形状首调用约为 18.34–19.36 秒。
  AOTI 编译打包复用了本轮验证的缓存，耗时约 7.48 秒。逐形状首调用、图数、JIT kernel 数和峰值
  分配量见 [SM120 实测日志](../../tests/output-sm120/20-PyTorch/TorchCompile/log-main.py.merged-workflows.log)。

## 动态形状与重编译

程序还让 `dynamic=False`、`dynamic=None` 和 `dynamic=True` 处理同一批量序列
`4, 8, 4, 12, 8, 16`。分别观察静态特化、自动动态化和首次编译即尝试动态化的行为。
日志记录每次推理后的累计编译次数，计数口径是 Dynamo 调用 Inductor 后端的次数。
每次推理都与 eager 核对输出。参见 [PyTorch 动态形状说明](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler_dynamic_shapes.html)。

统一 runner 以数值一致为通过条件。一次冷启动、单个模型的提速或退化属于实测结果。
参见 [torch.compile 模式](https://docs.pytorch.org/docs/stable/generated/torch.compile.html)
和 [编译性能分析](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler_profiling_torch_compile.html)。

## AOTInductor 部署

1. 用样例 batch 8 调用 `torch.export.export()`，声明合法 batch 范围为 1–16。用 eager 输出核对导出图，再用 AOTInductor 编译并写出 `model.pt2`。编译进程单独设置 `TORCHINDUCTOR_FREEZING=1`，让 Inductor 可以折叠固定权重计算，同时以 `inductor_configs={"max_autotune": True}` 搜索算子实现。
2. 用 `spawn` 启动独立 Python 进程，从文件加载 `model.pt2`，依次验证 batch `1, 2, 4, 8, 16`。
3. 用 CMake 和当前 PyTorch 的 LibTorch 编译 `inference.cpp`。独立的 C++ 进程加载同一个包，逐一核对分类概率和 Top-1。

`output/aoti/` 保留 `model.pt2`、BF16 输入和参考输出 `batch-*.bin`、编译缓存、CMake 构建文件和 `aoti_inference`。`output/` 下还保留各 JIT 模式、动态形状和 CPU 的缓存，以及 `torchscript/` 中的 `trace.pt` 和 `script.pt`。重跑前清理整个 `output/`。
AOTI 单独报告导出、打包、加载和逐 batch 调用时间。表中的稳态数据使用与 JIT 相同的预热和采样次数。

## 手动 CUDA Graph

使用 batch 16 的 BF16 `MnistGatedGemm`。在侧流预热后捕获一次计算图，把两个不同的输入依次复制到
同一块静态 GPU 缓冲区，验证每次 replay 的概率和 Top-1 都与对应的 eager 输出完全一致。
日志单独记录 capture 耗时和 100 次 replay 的总耗时。Replay 计时从输入已复制时开始，末尾只同步一次。此次 capture 为 1.296 ms，100 次 replay 合计 23.712 ms。
需要跨请求保留输出时，应复制会被下次 replay 覆盖的输出缓冲区。[PyTorch CUDA Graph 文档](https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-graphs)

## CPU eager 与 Inductor

在 CPU 上用同一个 BF16 `MnistGatedGemm` 和 batch 16 对比 eager 与 Inductor。分别用 1 个和最多
4 个 intra-op 线程启动独立进程，各自使用新编译缓存。单列首次编译及执行时间，分别预热后用
`torch.utils.benchmark.Timer` 测稳态中位数。CPU 阶段需要支持 CPU Inductor 的 C++ 工具链。
[PyTorch Benchmark 文档](https://docs.pytorch.org/docs/stable/benchmark_utils.html)

AMD Ryzen 7 7800X3D 上的实测稳态 P50，单位为 ms/次。

| Intra-op 线程 | CPU eager | CPU Inductor |
| ------------: | --------: | -----------: |
|             1 |    48.860 |       42.442 |
|             4 |    13.649 |       11.244 |

## TorchScript（deprecated）

PyTorch 已弃用 TorchScript。这段保留 CPU 上带 `if x.sum() > 0` 的小模型，用相同形状、内容符号相反
的输入，对比 `torch.jit.trace` 和 `torch.jit.script`。两份模型分别写入 `.pt` 后再加载。

| 方式     | 本例行为                                                       |
| -------- | -------------------------------------------------------------- |
| `trace`  | 记录正输入实际走过的分支。换成负输入后，加载的归档仍执行加法。 |
| `script` | 在 IR 中保留 `prim::If`。同一个归档可正确处理正、负输入。      |

Trace 的检查只覆盖提供的输入。Script 需要访问源码，并受 TorchScript 支持的 Python 子集和算子限制。
[TorchScript 文档](https://docs.pytorch.org/docs/2.15/jit.html) · [trace 文档](https://docs.pytorch.org/docs/2.15/generated/torch.jit.trace.html) · [script 文档](https://docs.pytorch.org/docs/2.15/generated/torch.jit.script.html)
