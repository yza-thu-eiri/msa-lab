# C05-S03 · MMA 工作量推导练习（Scribe 配套题目归档）

2026-11-25。Learner 要求离线手写，先题面、分级提示、再详解。此文件保存同轮 16 页 PDF 的核心题目、提示及解析账本，非逐字排版副本。依据 abb9cb6 的 S02 Review、C05 findings/progress 和实际源码；不新增实测，不改变 S03 状态。

## 题面
1. 独立例：C[16,32]=A[16,128]×B[128,32]，MMA m16n8k16。求 M/N/K 分块数、几何覆盖；解释 K 累加和 N 拼接。
2. 真实 Tile：G=8，D=64，block=16，High 每 CTA 8 个有效 Head，Low 1 个，均 M16。写有效/名义 Q、S/P、O_partial shape，求 QK/PV 覆盖和组内 M 有效率；解释 Mask。
3. 独立例：几何覆盖 16 MMA，4 Warp，分工每 Warp 4 条或复制每 Warp 16 条。每 CTA 5 轮、Grid 100 CTA；求动态总数，指出不能无条件乘 Warp 数。
4. 独立例：12 CTA，valid_count=1/2/4 对应 2/3/7 CTA。每轮 6 静态指令、4 Warp 均执行，假设 PTX 到 HMMA 一对一。求累计循环、动态 HMMA、误用最大循环次数的误差。
5. 真实 K8：B=1,N=4096,Hq=32,Hkv=4,D=64,G=8,4 Warp，M16/N16/D64。High owner=(b,qtoken,hkv)，Low=(b,qtoken,hq)；High valid_count 1..7 各64 CTA，8 对应15936 CTA。求 Grid、累计循环、每轮指令数、HMMA 和混杂。已知 High 4 Warp 执行的模型与 NCU 闭合；Low 是预测。
6. 变式 K2：其余参数同 K8，前16 token 选1块，其余4080 token 选2块。推导两个 histogram、累计循环、HMMA 预测、实测不符应查什么。选做：假设48 SM、4 CTA/SM，求名义 Waves。

## 分级提示
- 1：先写 C[M,N]=A[M,K]×B[K,N]；分别除以16/8/16；一个输出块需要沿K累加。
- 2：有效 M 是 Head 数；名义 M=16；PV 的归约轴是 token block；全组累计行才是公平分母。
- 3：对每个 Warp 执行次数求和；再乘循环、CTA；不从几何覆盖直接猜 Warp 复制。
- 4：直方图逐项乘频数再求和；每轮动态量乘累计轮数；错误模型用最大 valid_count。
- 5：owner 决定 Grid；64×(1+…+7)+15936×8；Low support 复制 G 次；检查静态指令与实际 Warp 执行合同。
- 6：token 数乘各 owner 对应的 Head 数得到 CTA 数；重新求和，不能沿用 K8 循环数；检查实际输入与动态指令路径。

## 解析账本
1. M/N/K=16/32/128，分块1/4/8，覆盖32。每个 C[16,8] 的8个部分乘积相加，4个输出列块拼接。
2. High/Low 有效 Q=8×64/1×64，S/P=8×16/1×16，O=8×64/1×64；名义分别16×64、16×16、16×64。QK=(16/16)(16/8)(64/16)=8；PV=(16/16)(64/8)(16/16)=8。组内名义行16/128，有效8/8，有效率50%/6.25%，不是Tensor Pipe利用率。Mask不让dense MMA跳过零值。
3. A:16×5×100=8000；B:64×5×100=32000。检查Distributed Layout、PTX、SASS、控制流/predicate和动态计数。
4. L=2×1+3×2+7×4=36；每轮24，Grid 864；错误48×24=1152，多288。
5. High/Low Grid=16384/131072；累计循环129280/1034240；每轮16×4=64（当前High证据闭合，Low待验）；HMMA=8273920（既有实测）/66191360（预测）。同时改变CTA、名义MMA、KV请求，不是纯KV消融。
6. High histogram 64/16320，Low 512/130560；循环32704/261632；假设路径不变，HMMA 2093056/16744448（均预测）；先查launch/valid_count与实际指令执行。名义Waves=16384/192≈85.33、131072/192≈682.67，不是实际同步批次或时延。

## 可迁移空白账本
数学有效 M/N/K → 名义 Tile → 单指令尺寸 → 几何覆盖 → Warp 分工/复制/控制流 → 每 CTA 每轮动态指令 → Grid owner → valid_count histogram → 全 Grid 动态指令 → NCU 核验与边界。每层写量、单位、证据来源。Learner 独立完成程度待下次对话确认。
