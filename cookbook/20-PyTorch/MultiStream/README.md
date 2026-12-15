# 用 CUDA stream 并行计算双塔模型

两个 `MnistGatedGemm` 塔读取同一个 BF16 MNIST 图像批次，分别使用独立权重。每塔都有卷积前端、门控残差块、FFN 和额外的 GEMM，输出 10 类概率。最后沿类别维拼接，得到 `[batch, 20]`。选用拼接可以分别核对两个塔的结果。默认测试 batch 1 和 16。

运行 `python3 main.py` 即可执行全部路线。也可以在 cookbook 根目录运行统一测试。

```bash
python3 tests/run_tests.py --case 20-PyTorch/MultiStream
```

| 路线            | 单流对照                       | 双流实现                                               |
| --------------- | ------------------------------ | ------------------------------------------------------ |
| Eager           | 在调用方 stream 依次调用两个塔 | Python 外层用两个 CUDA event 分流和汇合                |
| `torch.compile` | 用 Inductor 编译完整 `forward` | 在模型内显式指定 stream 和 event，再编译完整 `forward` |
| 整图 AOTI       | 一个包在调用方 stream 运行     | 把显式 stream 和 event 随图编进同一个包，先验证数值    |
| 拆包 AOTI       | 同一 stream 依次调用两个独立包 | 由 Python 外层将两个包提交到不同 stream                |
| 手工 CUDA Graph | 捕获整图 AOTI 或拆包单流       | 捕获拆包双流，连同两个 event 一起 replay               |

## 分流、同步与抓图

两塔共用输入，调用方在输入就绪后记录 `ready`，辅助流等待后运行左塔。同时，调用方运行右塔，等辅助流记录 `done` 后拼接。外层分流用 `record_stream()` 向 CUDA allocator 标记跨流使用的张量。双流 CUDA Graph 捕获复用相同的 fork/join，replay 在固定地址运行，每次把请求复制到静态输入。每种 replay 都使用独立的 AOTI loader。 [CUDA stream 与捕获语义](https://docs.pytorch.org/docs/2.15/notes/cuda.html#usage-with-multiple-streams)

普通单 GPU 编译图默认在调用方 stream 提交。例子的双流路线显式指定了分支位置和依赖。两条流都提交了 kernel 时，可以用 GPU trace 验证实际重叠。

单包 AOTI 在 `forward` 内先创建辅助流，再创建 event，并关闭 `reorder_for_locality` 和 `reorder_for_peak_memory`。NGC 26.09 的 C++ wrapper 将左塔的 ATen 调用放进辅助流，却仍把调用方的 stream 传给左塔的 Triton launcher。示例仅在编译显式双流包时修正该启动参数，编译结束后恢复原代码生成器。两塔继续使用相同模型、精度和 event 依赖。双流 CUDA Graph replay 由拆包路径演示。 [AOTI C++ wrapper 源码](https://github.com/pytorch/pytorch/blob/main/torch/_inductor/codegen/cpp_wrapper_gpu.py)

## Runner pool

Batch 16 另外验证两个宿主线程分别从自己的 CUDA stream 提交完整请求。程序对比共享的 `num_runners=1` 和 `num_runners=2`，并在加载 API 支持时验证 `use_stream_affinity=True`。这里每次请求仍在一条流上运行。Runner pool 管理同时到达的多个请求，拆包双流降低的是一个请求内部两塔的串行依赖。

## 延迟和输出文件

每条路线先验证两个输入的完整输出，再分别预热。正式测量交替提交两个输入，每路记录 60 次请求的墙钟 p50 和 p95。计时结束前同步调用方 stream，包含主机提交、event、拼接及 replay 的输入拷贝。导出、编译、加载、预热和 CUDA Graph 捕获均在计时之前。各 batch 使用各自的 AOTI 包和 CUDA Graph。

比较拆包单流和双流可以隔离分流的影响。再比较两者的 replay，可以观察降低主机提交开销后的变化。整图和拆包之间还会受到算子融合与布局的影响。

中间产物统一写入 `output/`。AOTI 包和 PyTorch profiler trace 按 batch 存放在 `output/batch-*/`，编译缓存分别放在 `output/inductor/` 和 `output/triton/`。在 Perfetto 打开 `streams.json`，可以在对应的 CPU 标记下检查 GPU kernel 所在的 stream 和时间重叠。重跑前重建 `output/`。

## SM120 实测

RTX PRO 5000（SM120），PyTorch `2.14.0a0+b2c75dd062.nv26.09`，CUDA 13.4。表中为 p50，单位 ms。完整日志同时记录了 p95 和数值误差。 [测试日志](../../tests/output-sm120/20-PyTorch/MultiStream/log-main.py.two-towers-fixed.log)

| 路线                     |      Batch 1 |     Batch 16 |
| ------------------------ | -----------: | -----------: |
| Eager 单流               |        1.076 |        1.444 |
| Eager 双流               |        1.093 |        1.465 |
| `torch.compile` 单流     |        0.412 |        0.474 |
| `torch.compile` 显式双流 |        0.494 |        0.565 |
| 整图 AOTI 单流           |        0.245 |        0.319 |
| 整图 AOTI 显式双流       |        0.254 |        0.335 |
| 拆包 AOTI 单流           |        0.267 |        0.334 |
| 拆包 AOTI 双流           |        0.320 |        0.391 |
| 整图 AOTI replay         |        0.140 |        0.252 |
| 拆包 AOTI 单流 replay    |        0.130 |        0.242 |
| 拆包 AOTI 双流 replay    |    **0.093** |    **0.196** |

整图 AOTI 显式双流通过两档数值校验，最大绝对概率误差分别为 0.0002597 和 0.0003107。Profiler 确认两档均在两条 CUDA stream 上提交 kernel。它的 p50 略高于整图单流。使用相同的两个 AOTI 子包时，双流 replay 相较单流 replay 将 batch 1 和 16 的 p50 分别降低约 28% 和 19%。Runner pool 的 1 和 2 runner 均验证通过。 [GPU trace 摘要](../../tests/output-sm120/20-PyTorch/MultiStream/log-stream-profile.two-towers-fixed.log)
