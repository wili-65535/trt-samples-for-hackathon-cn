# 拆成两个 AOTI 包，由外层分流

进入本目录执行 `python3 main.py`。程序先将两个分支各自导出和打包，再从文件加载。外层选择让两包共享调用方流，或把第一个包放到一条辅助流上。两种调度共用同样的包，最后都在调用方流拼接。实验另有一个完整图 AOTI 包作为对照。

对三种路径分别用独立 loader 做 CUDA Graph capture。双流路径在 capture 内用 event 形成 fork/join，两个包的 kernel 一起 replay。完整的延迟包含模型前的静态输入拷贝，以及拆包路径的输出拼接。如何独立比较拆包、分流和 replay 的影响，见[多 stream 总览](../README.md)。
