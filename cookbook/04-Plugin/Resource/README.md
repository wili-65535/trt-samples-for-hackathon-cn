# Resource

+ Example of using TensorRT `IPluginResource` to share information between two `PluginV3` layers in one network.
+ `ResourceWriter` writes info into shared resource, then `ResourceReader` reads and prints it.

+ Steps to run.

```bash
make build
python3 main.py
./main.exe
```

[Resource-2](../Resource-2/README.md) uses the same resource API to share GPU weights across engines and verifies the resource lifetime.
