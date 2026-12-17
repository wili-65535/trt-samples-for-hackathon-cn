# 双卡 Prefill/Decode 请求队列

运行 `python3 main.py`。GPU 0 的 prefill engine 生成合成 KV，GPU 1 的 decode engine 根据页序分四步读取 KV。用请求 ID 跟踪两张卡之间的 KV 和页序，消费端完成后才把 slot 归还给后续请求。

比较深度 1 和 2，验证队列满时的背压，以及 7 个请求、28 个 token 和全部页序。P2P 和锁页主存两路各自与同一个确定性参考对照。首 token 统计采用主机取出最老请求并观察完成事件的时间。
