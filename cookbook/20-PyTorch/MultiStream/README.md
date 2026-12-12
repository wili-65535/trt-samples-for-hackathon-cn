# 用 CUDA stream 并行计算图的独立分支

下面五个例子使用同一个合成模型。输入是 `[batch, 512]` 的 FP16 张量，两路使用独立的随机权重。每路串联四个残差 GEMM，通过 `torch.addmm(x, x, W)` 在一次调用中完成矩阵乘法和残差加法，最后沿特征维拼接为 `[batch, 1024]`。模型有约 210 万个参数，FP16 权重约 4 MiB，运行时现场生成。

```mermaid
flowchart LR
    X["输入 x"] --> L["分支 A · 4 层残差线性变换"]
    X --> R["分支 B · 4 层残差线性变换"]
    L --> J["torch.cat"]
    R --> J
```

| 独立示例 | 对照 |
| --- | --- |
| [Eager](Eager/README.md) | Python 外层用 event 分流，与 eager 单流比较。 |
| [TorchCompile](TorchCompile/README.md) | 编译完整的 `forward`，比较默认单流和模型内显式双流。 |
| [AOTIFullGraph](AOTIFullGraph/README.md) | 完整图导出一个包，在调用方 stream 上运行，并比较单流 CUDA Graph replay。 |
| [AOTIExplicitStreams](AOTIExplicitStreams/README.md) | 显式 stream 和 event 随图编进一个 AOTI 包。 |
| [AOTISubgraphs](AOTISubgraphs/README.md) | 两路分别导出，外层管理 stream 和 event。比较相同分区串行、并行，以及各自的 CUDA Graph replay。 |

在任一示例目录运行 `python3 main.py`。也可以从 cookbook 根目录用统一 runner 运行这五个例子。

```bash
python3 tests/run_tests.py --include '20-PyTorch/MultiStream/**'
```

## 自动分流与显式分流

普通单 GPU 图默认在调用方 stream 上提交。TorchInductor 有编译用户指定的 CUDA stream 和 event 的能力，目前没有公开通用开关，能为任意独立计算分支自动选择 stream 并插入同步。上游仍在讨论这种调度。分布式 collective 与计算重叠是面向通信的优化。 [PyTorch 多 stream 编译介绍](https://www.youtube.com/watch?v=IojVo90wG7o) · [自动调度提案](https://github.com/pytorch/pytorch/issues/189521) · [PyTorch 2.14 发布记录](https://pytorch.org/blog/pytorch-2-14-release-blog/)

显式双流有两个依赖。调用方 stream 在输入准备好后记录 `ready`，辅助流等待后运行分支 A。调用方同时运行分支 B，之后等辅助流的 `done`，再做拼接或归约。两次等待都只约束相应的 GPU stream，CPU 仍可继续提交。外层调度还用 `record_stream()` 告知 CUDA allocator，辅助流读取了输入，调用方流读取了分支 A 的输出。 [CUDA stream 及张量生命周期](https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-streams)

单包 AOTI 对 stream API 的支持取决于 PyTorch 构建。本机的 AOTI C++ wrapper 拒绝图内的 `wait_stream()`。示例改用显式 `record_event()` 和 `wait_event()`，并在 `forward` 中先创建辅助流，再创建 event。此前在本机把这些对象存成模块成员的探针里，生成代码将分支和 event 放到不同的辅助流。检查生成代码或 GPU trace 可以发现这种同步错误，即使一次小输入对照碰巧通过。 [AOTI C++ wrapper 源码](https://github.com/pytorch/pytorch/blob/main/torch/_inductor/codegen/cpp_wrapper_gpu.py)

本机首版的单包 AOTI 多层残差图还暴露了两处问题。入口等待被重排到部分辅助流 kernel 之后，且辅助流分支的 Triton 逐元素 kernel 仍收到调用方流。最终示例采用由 ATen 提交的残差 GEMM，并仅在单包对照里把 `reorder_for_locality` 和 `reorder_for_peak_memory` 都设为 `False`。这些是针对已测构建的限制，遇到不同算子或编译器版本时仍要核对 event 与 kernel 的顺序。

拆包路径在 Python 外层管理 fork/join。两个包里的计算各自在调用它们的 stream 上执行，因此可以由同一个外层 CUDA Graph 捕获。Replay 使用固定地址，例子每次把请求复制到静态输入并持续持有 AOTI loader。各路 replay 都用独立的 loader 实例。单包 AOTI 的内部辅助流在本机构建中禁止 capture，上游的 AOTI lazy CUDA Graph 模式也列出了 side stream 限制。 [CUDA Graph 多 stream 语义](https://docs.pytorch.org/docs/stable/notes/cuda.html#usage-with-multiple-streams) · [AOTInductor CUDA Graph 限制](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_aot_inductor.html#running-as-cuda-graphs)

## 如何读延迟

每个路线分别验证两个输入的完整输出，随后交替提交这两个请求。程序报告 60 次稳态请求的墙钟 p50 和 p95，计时在调用方 stream 完成时结束，包含 CPU 提交开销以及 replay 的输入拷贝。导出、编译、加载和 capture 在计时窗口之外。默认测试 batch 16 和 1024，用来观察提交开销、event 开销和 GPU 资源争用的影响。

在拆包示例中，比较 `split serial` 和 `split parallel` 可以隔离分流本身的影响。对 replay 再做同样的比较，可以查看减少主机提交之后还剩多少收益。整图与拆包之间还可能出现融合、内存布局和拼接开销的变化。两路确实在不同 stream 上提交，也可能因占用相同的 SM 或带宽而重叠有限。需要确认并发机制时，查看 GPU trace 上两个分支的 kernel 是否在时间上重叠。

## SM120 实测

RTX PRO 5000（SM120）、PyTorch `2.14.0a0+b2c75dd062.nv26.09`、CUDA 13.4。下表为稳态请求 p50，单位 ms。

| 路线 | Batch 16 | Batch 1024 |
| --- | ---: | ---: |
| Eager 单流 | 0.073 | 0.078 |
| Eager 双流 | 0.091 | 0.096 |
| torch.compile 单流 | 0.118 | 0.123 |
| torch.compile 双流 | 0.167 | 0.176 |
| 同编译配置下的 AOTI 单流 | 0.059 | 0.065 |
| 单包 AOTI 显式双流 | 0.061 | 0.069 |
| 默认整图 AOTI | 0.070 | 0.077 |
| 拆包 AOTI 单流 | 0.076 | 0.082 |
| 拆包 AOTI 双流 | 0.107 | 0.114 |
| 默认整图 AOTI replay | 0.037 | 0.055 |
| 拆包 AOTI 单流 replay | 0.031 | 0.051 |
| 拆包 AOTI 双流 replay | **0.022** | 0.052 |

Batch 16 时，同样两个 AOTI 包做双流 replay，p50 从 0.031 ms 降到 0.022 ms，低约 29%。Batch 1024 时两种拆包 replay 的结果接近。直接双流调用在这组模型上更慢，单包显式双流最接近它自己的单流对照。表格最后六行来自同一次拆包对照运行。 [SM120 测试日志](../../tests/output-sm120/20-PyTorch/MultiStream/)

另外用 PyTorch profiler 记录两档 batch 各一次请求。整图 AOTI 的 kernel 落在一条流，单包显式双流和拆包双流各落在两条流。在这组采样中，只有拆包双流 replay 观测到两条流上的 kernel 同时运行，分别重叠约 5.3 µs 和 23.9 µs。Batch 1024 有重叠仍未降低端到端延迟，说明还需要计入 event、拼接和输入拷贝。 [GPU stream trace 摘要](../../tests/output-sm120/20-PyTorch/MultiStream/log-stream-profile.log)
