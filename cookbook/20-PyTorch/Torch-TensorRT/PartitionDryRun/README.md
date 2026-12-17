# Torch-TensorRT 分区预检

在本目录执行 `python3 main.py`。同一个 FP32 模型有两组 Linear + ReLU，中间通过 `torch_executed_ops` 将 `aten.sin.default` 明确留给 PyTorch。固定输入形状和算子名单，只改变 `min_block_size`。

| `min_block_size` | 预期 TensorRT 分区 | PyTorch 的工作 |
| --- | ---: | --- |
| 1 | 2 | 执行中间的 `sin` |
| 16 | 0 | 执行整张小图 |

`dryrun=报告路径` 会做 lowering、检查算子支持并划分子图。报告中每个 `TRT Engine` 条目描述预计转换的分区；此时返回的 TRT 候选仍是 FX 子图。随后用同样设置做一次正常编译，检查实际 runtime 分区数和 PyTorch 中的 `sin`，并与 eager 做数值对照。

从 `output/min-block-1.txt` 与 `output/min-block-16.txt` 对比算子支持率和实际分区。算子支持率可以相同，较高的分区门槛仍会排除小分区。报告和 timing cache 在每次运行前清理。

实测于 RTX PRO 5000（SM120）、Torch-TensorRT 2.14.0a0。两档数出的实际分区分别为 2 和 0，与 dry run 一致。

[上游 Dryrun Mode](https://docs.pytorch.org/TensorRT/tutorials/compilation_analysis/dryrun.html) · [固定版本源码](https://github.com/pytorch/TensorRT/blob/d90bbc7fdb7ba549b002e62658d11591c332bfdc/docsrc/tutorials/compilation_analysis/dryrun.rst)
