# GQA：数学共享与物理 K/V IO

**核心命题（math / code-contract）**：一个 KV head 为多个 Q heads 服务是 GQA 的数学语义；只有实现真的复用了这些 K/V 数据，才可能带来相应的物理访存收益。

令 `G=Hq/Hkv`，Main Q 是 `[B,N,Hq,D]`，K/V 为 `[B,N,Hkv,D]`。使用 `repeat_interleave` 扩大 KV head 数量虽然可以维持注意力数学语义，却可能产生物化复制；在不同 tile/kernel 中也可能重复读取相同 KV。真实 IO 效益需看实现。

**限制**：不能从 `Hkv<Hq` 直接推断某个 Tensor Core Kernel 的 latency 改善。要结合 [执行成本](execution-cost.md) 和 [Support 合同](support.md)。

**来源**：[Phase 1 Summary](https://github.com/yza-thu-eiri/msa-lab/blob/be0f2c8df17592b4a000fc71f8e7c85b79a5c282/docs/course_context/PHASE1_SUMMARY.md)（`code-contract` / 物理复用边界）。