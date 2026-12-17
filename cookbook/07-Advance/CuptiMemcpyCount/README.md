# 用 CUPTI 计数 HtoD

运行 `python3 main.py`。脚本构建 ReLU plan，编译并运行 C++。同一个 TensorRT context 分别执行一次显式上传和一次 GPU 常驻输入。CUPTI 记录 HtoD 次数与字节，两路都逐元素校验输出。

| 输入 | HtoD 次数 | 字节 |
| --- | ---: | ---: |
| 主存上传 | 1 | 1024 |
| GPU 常驻 | 0 | 0 |

预热及输出回读位于观测窗口外。CMake 工件和 plan 放在 `output/`，需要 CUDA Toolkit 中的 CUPTI 和 TensorRT C++ SDK。
