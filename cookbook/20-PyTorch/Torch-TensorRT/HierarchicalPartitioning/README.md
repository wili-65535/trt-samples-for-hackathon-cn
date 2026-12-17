# TensorRT 与 Inductor 分层分区

运行 `python3 main.py`。分区器把两侧 Linear + ReLU 交给 TensorRT，把中间的 `sin` 交给 Inductor。脚本检查两个 TensorRT 模块、一次 Inductor 编译及 eager 数值。分区图和 Inductor FX 图写入 `output/`。例子使用安装版的低层分区接口。

[上游分区文档](https://docs.pytorch.org/TensorRT/contributors/partitioning.html)
