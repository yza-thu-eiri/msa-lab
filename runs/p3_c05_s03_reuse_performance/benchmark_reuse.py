"""P3-C05 S03: mechanical paired Sparse Main benchmark; no learner kernel changes."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
C04 = ROOT / "runs/p3_c04_sparse_main_learner"
PERF = ROOT / "runs/p3_c04_s05_performance"
C05 = ROOT / "runs/p3_c05_gluon_sparse_main"
PAIRS = {
    "q": ("baseline", "q_hoisted"),
    "gqa": ("q_hoisted", "low_reuse"),
}
CASES = {"n256k2": (256, 2), "n4096k2": (4096, 2), "n4096k8": (4096, 8)}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", choices=CASES, default="n256k2")
    p.add_argument("--pair", choices=PAIRS, default="q")
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--smoke-only", action="store_true")
    p.add_argument("--cycles", type=int, default=3)
    p.add_argument("--samples", type=int, default=20, help="每个 ABBA block 的样本数")
    p.add_argument("--replays", type=int, default=10, help="每个样本包含的 single-call Graph replay 数")
    p.add_argument("--warmup-seconds", type=float, default=2.0)
    p.add_argument("--capture-warmup", type=int, default=10)
    p.add_argument("--evict", action="store_true", help="每个 block 前 eviction attempt，再 warmup")
    p.add_argument("--l2-bytes", type=int, default=0)
    p.add_argument("--eviction-multiplier", type=float, default=4.0)
    p.add_argument("--dump-ir", action="store_true")
    args = p.parse_args()
    if any(getattr(args, key) <= 0 for key in ("cycles", "samples", "replays", "capture_warmup")):
        p.error("cycles/samples/replays/capture-warmup 必须为正")
    if not math.isfinite(args.warmup_seconds) or args.warmup_seconds <= 0:
        p.error("warmup-seconds 必须为有限正值")
    if args.l2_bytes < 0 or not math.isfinite(args.eviction_multiplier) or args.eviction_multiplier <= 1:
        p.error("L2 bytes 或 eviction multiplier 非法")
    if not args.plan_only and args.output_dir is None:
        p.error("实际运行必须指定 --output-dir，建议使用 run_s03.sh")
    return args


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n")


def make_fixture(case, device, c04, torch):
    n, ksel = CASES[case]
    if case == "n256k2":
        return c04.make_fixed_fixture(c04.FIXTURE_CONFIGS["n256"], device=device)
    cfg = c04.FixtureConfig(
        name=case, batch_size=1, sequence_length=n, num_query_heads=32,
        num_kv_heads=4, head_dim=64, block_size=16, k_sel=ksel,
        seed=c04.FIXTURE_CONFIGS["n256"].seed,
    )
    # 沿用 C04 的 CPU FP32 随机数生成方式，再转 FP16。
    # 两个 N4096 case 的 Q/K/V 数值完全相同。
    rng = torch.Generator(device="cpu").manual_seed(cfg.seed)
    def rand(heads):
        return (torch.randn((1, n, heads, 64), generator=rng,
                            dtype=torch.float32) * 0.5).to(device=device, dtype=torch.float16)
    q, k, v = rand(32), rand(4), rand(4)
    # 每个 query/group 选择 local block + 从原 C04 remote anchor
    # 开始的互异历史 blocks；K8 的有效支持包含 K2 的支持。
    # 这是 synthetic fixed support，不是实际 Index/Selection 输出。
    ids = torch.full((1, n, 4, ksel), -1, dtype=torch.int64)
    counts = torch.empty((1, n, 4), dtype=torch.int64)
    for t in range(n):
        local = t // 16
        count = min(ksel, local + 1)
        for h in range(4):
            remote = [] if local == 0 else [
                (t + h + j) % local for j in range(count - 1)
            ]
            row = sorted(remote + [local])
            ids[0, t, h, :count] = torch.tensor(row, dtype=torch.int64)
            counts[0, t, h] = count
    return c04.SparseMainFixture(
        config=cfg, q=q, k=k, v=v, block_ids=ids.to(device), valid_count=counts.to(device)
    )


def tensor_digest(tensor):
    # CPU copy/hash 在计时前，便于跨 case/运行核对输入身份。
    return hashlib.sha256(tensor.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def make_launcher(module, name, fixture, o, lse):
    q, k, v = fixture.q, fixture.k, fixture.v
    ids, counts = fixture.block_ids, fixture.valid_count
    b, n, hq, d = q.shape
    hkv = k.shape[2]
    grid = (b * n * (hq if name == "low_reuse" else hkv),)
    # 唯一目标：直接发射已存在的 JIT kernel；不在此分配、验证或填充。
    def launch():
        return module.sparse_main_gluon_kernel[grid](
            q, k, v, ids, counts, o, lse,
            b, n, hq, hkv, d, ids.shape[-1], fixture.block_size,
            1.0 / math.sqrt(d),
            *q.stride(), *k.stride(), *v.stride(), *ids.stride(), *counts.stride(),
            *o.stride(), *lse.stride(),
            BLOCK_M=module.BLOCK_M, BLOCK_N=module.BLOCK_N, BLOCK_D=module.BLOCK_D,
            num_warps=module.NUM_WARPS,
        )
    return launch, grid


def spot_oracle(fixture, torch):
    # C04 selected-row 独立数学检查的同一思路。
    # 加入局部块边界、Ksel 饱和边界，并检查所有 Hq。
    cfg = fixture.config
    n, g = cfg.sequence_length, cfg.group_size
    candidates = (0, 15, 16, 31, 32, (cfg.k_sel - 1) * 16 - 1,
                  (cfg.k_sel - 1) * 16, (cfg.k_sel - 1) * 16 + 1, n // 2, n - 2, n - 1)
    rows = []
    for t in sorted({i for i in candidates if 0 <= i < n}):
        for hkv in range(cfg.num_kv_heads):
            count = int(fixture.valid_count[0, t, hkv].item())
            blocks = fixture.block_ids[0, t, hkv, :count]
            tokens = (blocks[:, None] * 16 + torch.arange(16, device=blocks.device)).reshape(-1)
            tokens = tokens[(tokens <= t) & (tokens < n)]
            qs = fixture.q[0, t, hkv*g:(hkv+1)*g].float()
            ks = fixture.k[0, tokens, hkv].float()
            vs = fixture.v[0, tokens, hkv].float()
            scores = qs @ ks.T / math.sqrt(cfg.head_dim)
            rows.append((t, hkv, count, int(tokens.numel()),
                         torch.softmax(scores, dim=-1) @ vs, torch.logsumexp(scores, dim=-1)))
    return rows


def check_output(name, fixture, o, lse, c04, torch, full_oracle, rows):
    if not bool(torch.isfinite(o).all().item()) or not bool(torch.isfinite(lse).all().item()):
        raise AssertionError(f"{name}: 输出有 NaN/Inf，可能未完整覆盖 sentinel")
    if full_oracle is not None:
        err_o = c04.report_difference(name + "_o", o, full_oracle.output,
                                     rtol=c04.O_RTOL, atol=c04.O_ATOL)
        err_l = c04.report_difference(name + "_lse", lse, full_oracle.lse,
                                     rtol=c04.LSE_RTOL, atol=c04.LSE_ATOL)
        if err_o or err_l:
            raise AssertionError(f"{name}: full Oracle mismatch")
        return {"mode": "full_frozen_gathered_and_masked_crosschecked",
                "o_mismatch": err_o, "lse_mismatch": err_l}
    checked = []
    g = fixture.config.group_size
    for t, hkv, count, ntokens, expected_o, expected_l in rows:
        actual_o = o[0, t, hkv*g:(hkv+1)*g].float()
        actual_l = lse[0, t, hkv*g:(hkv+1)*g]
        torch.testing.assert_close(actual_o, expected_o, rtol=c04.O_RTOL, atol=c04.O_ATOL)
        torch.testing.assert_close(actual_l, expected_l, rtol=c04.LSE_RTOL, atol=c04.LSE_ATOL)
        checked.append({"query": t, "hkv": hkv, "heads": g, "valid_count": count,
                        "effective_tokens": ntokens,
                        "o_max_abs": float((actual_o-expected_o).abs().max().item()),
                        "lse_max_abs": float((actual_l-expected_l).abs().max().item())})
    return {"mode": "selected_query_group_spot_all_heads", "checked": checked}


def gpu_state():
    # 只读取设备状态，不自动锁频。单 GPU 可见性由 run() 检查。
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    selector = visible or "0"
    fields = ("index,uuid,name,utilization.gpu,clocks.current.sm,clocks.current.memory,"
              "temperature.gpu,power.draw,pstate,memory.used")
    cmd = ["nvidia-smi", "-i", selector, "--query-gpu=" + fields, "--format=csv,noheader,nounits"]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=15)
        lines = result.stdout.strip().splitlines()
        if len(lines) != 1:
            raise RuntimeError(f"unexpected nvidia-smi rows: {len(lines)}")
        vals = [v.strip() for v in lines[0].split(",")]
        if len(vals) != len(fields.split(",")):
            raise RuntimeError("unexpected nvidia-smi fields")
        return dict(zip(fields.split(","), vals, strict=True))
    except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
        return {"query_error": str(exc), "selector": selector}


def capture(launch, args, torch, cudart):
    # 复用 C04 side-stream warmup + keep_graph + real node count + instantiate 口径。
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(args.capture_warmup):
            launch()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph):
        launch()
    torch.cuda.synchronize()
    error, _nodes, node_count = cudart.cudaGraphGetNodes(cudart.cudaGraph_t(graph.raw_cuda_graph()))
    if error != cudart.cudaError_t.cudaSuccess or int(node_count) != 1:
        raise RuntimeError(f"期望 single-kernel graph: error={error}, nodes={node_count}")
    graph.instantiate()
    return graph, int(node_count)


def prewarm(graph, seconds, torch):
    start = time.monotonic()
    count = 0
    while True:
        for _ in range(32):
            graph.replay()
        count += 32
        torch.cuda.synchronize()
        if time.monotonic() - start >= seconds:
            return count


def event_sample(graph, repeats, start, end):
    start.record()
    for _ in range(repeats):
        graph.replay()
    end.record()
    end.synchronize()
    return float(start.elapsed_time(end) * 1000 / repeats)


def distribution(values):
    values = sorted(values)
    def q(f):
        pos = (len(values)-1)*f
        lo, hi = math.floor(pos), math.ceil(pos)
        return values[lo] + (values[hi]-values[lo])*(pos-lo)
    return {"p10_us": q(.1), "median_us": statistics.median(values), "p90_us": q(.9),
            "min_us": values[0], "max_us": values[-1], "n": len(values)}


def run(args):
    import torch
    import triton
    import cuda.bindings.runtime as cudart
    for directory in (C04, PERF, C05):
        sys.path.insert(0, str(directory))
    import sparse_main_experiment as c04
    from cache_control import allocate_eviction_state

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    if (out / "manifest.json").exists():
        raise FileExistsError("拒绝覆盖已有 run")
    manifest = {"status": "STARTED", "arguments": vars(args), "pair": PAIRS[args.pair],
                "metric": "hot same-address amortized GPU Event us per single-call graph replay",
                "git_head": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
                "python": sys.version, "torch": torch.__version__, "triton": triton.__version__,
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    write_json(out / "manifest.json", manifest)
    if triton.__version__ != "3.6.0":
        raise RuntimeError(f"需要 Triton 3.6.0，实际 {triton.__version__}")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("需要恰好一个可见 CUDA GPU；请显式设置 CUDA_VISIBLE_DEVICES")
    device = torch.device("cuda:0")
    if torch.cuda.get_device_capability(device) != (8, 6):
        raise RuntimeError("本轮限定 SM86")
    # 明确 FP32 Oracle 的矩阵乘精度；不改变 Triton kernel 算法。
    torch.backends.cuda.matmul.allow_tf32 = False
    manifest.update({"device": str(torch.cuda.get_device_properties(device)), "gpu_before": gpu_state()})
    fixture = make_fixture(args.case, device, c04, torch)
    c04.validate_sparse_main_inputs(fixture.q, fixture.k, fixture.v, fixture.block_ids,
                                    fixture.valid_count, block_size=fixture.block_size)
    o = torch.empty_like(fixture.q)
    lse = torch.empty(fixture.q.shape[:-1], device=device, dtype=torch.float32)
    manifest.update({
        "fixture": asdict(fixture.config),
        "input_sha256": {name: tensor_digest(getattr(fixture, name))
                         for name in ("q", "k", "v", "block_ids", "valid_count")},
        "valid_count_histogram": torch.bincount(fixture.valid_count.flatten()).cpu().tolist(),
        "high_loop_iterations": int(fixture.valid_count.sum().item()),
        "low_loop_iterations": int(fixture.valid_count.sum().item()) * fixture.config.group_size,
        "addresses": {name: getattr(fixture, name).data_ptr()
                      for name in ("q", "k", "v", "block_ids", "valid_count")} |
                     {"o": o.data_ptr(), "lse": lse.data_ptr()},
        "oracle_tolerances": {"o": [c04.O_RTOL, c04.O_ATOL],
                              "lse": [c04.LSE_RTOL, c04.LSE_ATOL]},
    })
    write_json(out / "manifest.json", manifest)
    full = None
    rows = []
    if args.case == "n256k2":
        full, masked = c04.make_oracles(fixture)
        for name, a, b in (("o", full.output, masked.output), ("lse", full.lse, masked.lse)):
            if c04.report_difference("oracles_" + name, a, b,
                                     rtol=c04.ORACLE_RTOL, atol=c04.ORACLE_ATOL):
                raise AssertionError("冻结双 Oracle 不一致")
    else:
        rows = spot_oracle(fixture, torch)
    a, b = PAIRS[args.pair]
    graphs, resources, correctness = {}, {}, {}
    outputs = {}
    for name in (a, b):
        module = importlib.import_module("sparse_main_gluon_" + name)
        launch, grid = make_launcher(module, name, fixture, o, lse)
        o.fill_(float("nan"))
        lse.fill_(float("nan"))
        compiled = launch()
        torch.cuda.synchronize()
        correctness[name] = {"direct": check_output(name+"_direct", fixture, o, lse, c04, torch, full, rows)}
        resources[name] = {"grid": grid, "registers_per_thread": int(compiled.n_regs),
                           "spills": int(compiled.n_spills), "shared_bytes": int(compiled.metadata.shared),
                           "source": str(Path(module.__file__).relative_to(ROOT))}
        if args.dump_ir:
            for stage in ("ttgir", "ptx"):
                if stage in compiled.asm:
                    (out / f"{name}.{stage}").write_text(compiled.asm[stage])
        graph, nodes = capture(launch, args, torch, cudart)
        resources[name]["graph_nodes"] = nodes
        o.fill_(float("nan"))
        lse.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        correctness[name]["graph"] = check_output(name+"_graph", fixture, o, lse, c04, torch, full, rows)
        outputs[name] = (o.clone(), lse.clone())
        graphs[name] = graph
        write_json(out / "resources.json", resources)
        write_json(out / "correctness.json", correctness)
        print(name, resources[name], "correctness=PASS", flush=True)
    # 大 case 的独立 Oracle 是 spot；全量变体互比是额外回归而非独立 Oracle。
    for field, i, rt, at in (("o", 0, c04.O_RTOL, c04.O_ATOL),
                             ("lse", 1, c04.LSE_RTOL, c04.LSE_ATOL)):
        mismatch = c04.report_difference("pair_" + field, outputs[a][i], outputs[b][i], rtol=rt, atol=at)
        if mismatch:
            raise AssertionError("pair full-output parity mismatch")
    correctness["pair_full_output"] = {"o_mismatch": 0, "lse_mismatch": 0}
    write_json(out / "correctness.json", correctness)
    del outputs, full, rows
    if args.smoke_only:
        manifest.update({"status": "SMOKE_PASS_PERFORMANCE_UNREVIEWED", "gpu_after": gpu_state()})
        write_json(out / "manifest.json", manifest)
        print(manifest["status"], flush=True)
        return

    eviction = None
    if args.evict:
        eviction = allocate_eviction_state(device, requested_l2_bytes=args.l2_bytes,
                                           multiplier=args.eviction_multiplier)
        eviction.launch()  # 编译及预热 eviction，正式计时外
        torch.cuda.synchronize()
        manifest["eviction"] = {"l2_bytes": eviction.l2_bytes,
                                "buffer_bytes": eviction.buffer_bytes, "label": eviction.label}
    else:
        manifest["eviction"] = None
    write_json(out / "manifest.json", manifest)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    # Event 初始化在正式样本之前。
    start.record()
    end.record()
    end.synchronize()
    blocks, cycle_summaries = [], []
    with (out / "samples.csv").open("w", newline="") as raw:
        writer = csv.DictWriter(raw, fieldnames=["cycle", "block", "variant", "sample", "replays", "us_per_replay"])
        writer.writeheader()
        raw.flush()
        for cycle in range(1, args.cycles+1):
            # ABBA/BAAB 交替，每 cycle 含两次 A、两次 B。
            order = (a,b,b,a) if cycle % 2 else (b,a,a,b)
            cycle_blocks = []
            for idx, name in enumerate(order, 1):
                if eviction is not None:
                    eviction.launch()
                    torch.cuda.synchronize()
                # nvidia-smi 在 warmup 前，避免查询导致的空闲间隔污染第一样本。
                state = gpu_state()
                warm_replays = prewarm(graphs[name], args.warmup_seconds, torch)
                values = []
                for sample in range(1, args.samples+1):
                    us = event_sample(graphs[name], args.replays, start, end)
                    writer.writerow({"cycle": cycle, "block": idx, "variant": name,
                                     "sample": sample, "replays": args.replays, "us_per_replay": us})
                    raw.flush()
                    if not math.isfinite(us) or us <= 0:
                        raise RuntimeError(f"invalid event measurement {us}")
                    values.append(us)
                record = {"cycle": cycle, "block": idx, "variant": name,
                          "warmup_replays": warm_replays, "gpu_before_warmup": state,
                          "gpu_after_samples": gpu_state(), **distribution(values)}
                blocks.append(record)
                cycle_blocks.append(record)
                write_json(out / "blocks.json", blocks)
                print(json.dumps(record, ensure_ascii=False), flush=True)
            am = [r["median_us"] for r in cycle_blocks if r["variant"] == a]
            bm = [r["median_us"] for r in cycle_blocks if r["variant"] == b]
            av, bv = statistics.mean(am), statistics.mean(bm)
            cycle_summaries.append({"cycle": cycle, "order": list(order),
                                    "a_block_medians_us": am, "b_block_medians_us": bm,
                                    "a_mean_of_medians_us": av, "b_mean_of_medians_us": bv,
                                    "b_over_a": bv/av,
                                    "a_within_cycle_drift_pct": 100*(am[1]/am[0]-1),
                                    "b_within_cycle_drift_pct": 100*(bm[1]/bm[0]-1)})
            write_json(out / "paired_cycles.json", cycle_summaries)
    manifest.update({"status": "EXECUTION_PASS_PERFORMANCE_UNREVIEWED", "gpu_after": gpu_state()})
    write_json(out / "manifest.json", manifest)
    print(manifest["status"], flush=True)


if __name__ == "__main__":
    args = parse_args()
    n, k = CASES[args.case]
    print(json.dumps({"case": args.case, "N": n, "Ksel": k, "pair": PAIRS[args.pair],
                      "high_ctas": n*4, "low_ctas": n*32,
                      "cycles": args.cycles, "samples_per_block": args.samples,
                      "replays_per_sample": args.replays,
                      "warmup_seconds_per_block": args.warmup_seconds,
                      "eviction_attempt": args.evict, "smoke_only": args.smoke_only},
                     ensure_ascii=False), flush=True)
    if not args.plan_only:
        run(args)
