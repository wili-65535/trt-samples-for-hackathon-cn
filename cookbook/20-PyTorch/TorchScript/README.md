# 旧式 TorchScript 导出和推理

在本目录运行 `python3 main.py`。示例使用 CPU 张量，分别经 `torch.jit.trace` 和 `torch.jit.script` 生成 TorchScript。两份模型都先写入独立的 `.pt`，再用 `torch.jit.load` 加载，比较相同形状、内容符号相反的输入。

| 方式 | 录制或编译行为 | 本例结果 |
| --- | --- | --- |
| `trace` | 执行样例输入并记录实际经过的张量操作。Python 分支与循环的行为会按样例特化。 | 用正输入 trace 后，负输入仍做加法。`TracerWarning` 提示把 tensor 转成 Python bool 可能导致泛化错误。 |
| `script` | 编译 TorchScript 支持的 Python 子集。类型系统允许的控制流可保留到运行时。 | IR 中含 `prim::If`，同一个归档能正确处理正、负输入。 |

Trace 的样例检查只能覆盖给到它的输入。数据依赖分支和依赖状态的计算需要单独验证。Script 需要能访问源码，动态 Python 对象、部分第三方调用、语言特性和算子可能无法编译。两条路线都生成 TorchScript IR，可通过兼容的 TorchScript Python 或 LibTorch 运行时加载。PyTorch 已将 TorchScript 标为 deprecated，新建的 PyTorch 导出流程可参考 `torch.export` 以及本章的 AOTInductor 示例。 [TorchScript](https://docs.pytorch.org/docs/2.15/jit.html) · [trace](https://docs.pytorch.org/docs/2.15/generated/torch.jit.trace.html) · [script](https://docs.pytorch.org/docs/2.15/generated/torch.jit.script.html)
