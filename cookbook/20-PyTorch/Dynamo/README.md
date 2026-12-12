# TorchDynamo 和 FX 图

在本目录运行 `python3 main.py`。例子把自己的 backend 传给 `torch.compile`。TorchDynamo 根据 Python 字节码捕获一段张量计算，把 `torch.fx.GraphModule` 和输入交给 backend。这个 backend 打印图并返回 `graph.forward`，让 FX 图继续用 PyTorch 运算执行，便于单独观察捕获与 guard。批次顺序为 `4 → 7 → 4`，固定形状特化产生两次捕获，第三次复用第一份图。 [Dynamo 概览](https://docs.pytorch.org/docs/stable/torch.compiler_dynamo_overview.html) · [自定义 backend](https://docs.pytorch.org/docs/stable/torch.compiler_custom_backends.html)

## FX 图是什么

FX 是 PyTorch 的 Python 图处理工具。一个 `torch.fx.Graph` 由有先后顺序的节点组成，节点记录操作、参数和对前序节点的引用。常见节点类型是 `placeholder`、`get_attr`、`call_function`、`call_method`、`call_module` 和 `output`。用 `GraphModule` 包住图和它依赖的模块状态后，就能根据节点生成可执行的 Python `forward`。`graph` 适合看节点与依赖，`code` 适合看生成的 Python。 [torch.fx API](https://docs.pytorch.org/docs/2.15/fx.html)

同一段张量计算通过不同入口得到的 FX 图可能有不同层级的节点。本例会把三种图都打印出来。

| 工作流 | FX 图在其中的用途 |
| --- | --- |
| `torch.fx.symbolic_trace` | 用 Proxy 跟踪 Python 模块，得到可用于检查和改写的图。它会保留某些子模块或 Python 方法调用，Proxy 值驱动的普通 Python 控制流可能无法 trace。 |
| `torch.compile` | Dynamo 把捕获的 FX 图交给 backend。Guard 约束图的适用条件，模型也可能因 graph break 被切成多段。Inductor 可继续分解、融合和生成 kernel。 |
| `torch.export` → AOTInductor / Torch-TensorRT | `ExportedProgram` 包含 FX 图、输入输出签名、参数绑定和 shape 约束。导出图以 ATen 运算为主，可继续打包部署或转成 TensorRT 子引擎。 |
| `torch.onnx.export(..., dynamo=True)` | 导出器以 `ExportedProgram` 的 FX 图为中间表示，把 ATen 运算转译成 ONNX。 [ONNX 导出器](https://docs.pytorch.org/docs/stable/onnx_export.html) |
| FX 图变换 | 可用于子图提取、算子替换及量化，例如已有 FX graph mode 和基于导出图的图量化工作流。变换需要匹配各入口和当前阶段的算子层级。 |

可以沿 FX 图的输入依赖检查哪些分支只在输出处汇合，也可以据此提取子图。CUDA stream 分配、kernel 选择、显存复用和 event 同步由编译后端、运行时或显式代码决定。要部署时，使用对应工作流的产物，例如 `ExportedProgram` 或 AOTI 包。旧式 TorchScript 则使用自己的 IR，见[保存与加载例子](../TorchScript/README.md)。 [Export 编程模型](https://docs.pytorch.org/docs/stable/export.html) · [AOTInductor](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_aot_inductor.html)
