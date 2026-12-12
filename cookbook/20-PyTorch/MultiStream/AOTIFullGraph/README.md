# 单流整图 AOTInductor

进入本目录执行 `python3 main.py`。程序将完整双分支图导出、编译成一个 `.pt2` 文件，再从文件加载推理。两个 GEMM 分支都继承调用方当前的 CUDA stream。对同一个包另开 loader 做手动 CUDA Graph capture，对照 replay 减少提交的效果。

这个例子提供无需显式分区的部署基线。各分流路线和测量口径见[多 stream 总览](../README.md)。
