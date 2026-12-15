# Compile Cache

+ 两个进程使用各自的新建 Inductor 和 Triton 缓存目录。第一个进程执行 `torch.compile` 并序列化缓存，第二个进程加载缓存再对同一个模型和输入调用 `torch.compile`

+ Steps to run

```bash
python3 main.py
```
