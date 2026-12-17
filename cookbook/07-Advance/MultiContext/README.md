# Multi Context

+ Use multiple execution context to do inference.

+ Steps to run.

```shell
python3 main.py
```

+ This example has strong relationship with `../MultiOptimizationProfile`,  those two features can be used at the same time.

## Profile 切换成本

`case_profile_switch_cost` 用 `build_mnist_network_trt` 建立两档 profile，输入 batch 为 1 和 4。比较固定形状、同 profile 换形状、同 context 切 profile 与形状、两个预热 context。报告首次与立即重复的主机 enqueue / CUDA 事件中位数，并核对概率和 top-1。
