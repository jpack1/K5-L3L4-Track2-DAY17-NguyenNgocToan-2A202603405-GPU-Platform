"""Bonus · gloo all-reduce on CPU vs the ring formula t = 2(N-1)/N * S / B.

Run from the repo root:  .venv/Scripts/python submission/bonus/allreduce/allreduce_gloo.py
B is measured in the same run with a point-to-point send/recv between rank 0 and 1,
so the formula uses the bandwidth of this machine's loopback, not a guess.
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

SIZES_MB = [1, 4, 16, 64]
NS = [2, 4]
REPS = 20
PORT = 29517


def _timed(fn, reps=REPS):
    for _ in range(3):                     # warm-up
        fn()
    out = []
    for _ in range(reps):
        dist.barrier()
        t0 = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t0)
    return statistics.median(out)


def worker(rank, n, q):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(PORT + n))
    torch.set_num_threads(1)               # N processes share 6 cores: no intra-op oversubscription
    dist.init_process_group("gloo", rank=rank, world_size=n)
    res = {"allreduce_s": {}, "p2p_s": {}}
    for mb in SIZES_MB:
        x = torch.ones(mb * 2**20 // 4, dtype=torch.float32)
        res["allreduce_s"][mb] = _timed(lambda: dist.all_reduce(x))
        assert x[0].item() > 0
        if n == 2:                         # one-way bandwidth B from send/recv
            def p2p():
                if rank == 0:
                    dist.send(x, 1)
                else:
                    dist.recv(x, 0)
            res["p2p_s"][mb] = _timed(p2p)
    q.put(res)                             # every rank reports; main keeps the slowest
    dist.destroy_process_group()


def main():
    torch.set_num_threads(1)
    out = {"torch": torch.__version__, "python": sys.version.split()[0], "reps": REPS, "runs": {}}
    ctx = mp.get_context("spawn")
    for n in NS:
        q = ctx.SimpleQueue()
        mp.start_processes(worker, args=(n, q), nprocs=n, start_method="spawn")
        per_rank = [q.get() for _ in range(n)]
        out["runs"][n] = {
            "allreduce_s": {mb: max(r["allreduce_s"][mb] for r in per_rank) for mb in SIZES_MB},
            # p2p: the receiver's time is the honest one (send may return once buffered)
            "p2p_s": {mb: max(r["p2p_s"].get(mb, 0) for r in per_rank) for mb in SIZES_MB} if n == 2 else {},
        }
    p2p = out["runs"][2]["p2p_s"]
    B = max(mb * 2**20 / t for mb, t in p2p.items())          # bytes/s, best large-message rate
    out["B_bytes_s"] = B
    rows = []
    for n in NS:
        for mb, t in out["runs"][n]["allreduce_s"].items():
            pred = 2 * (n - 1) / n * mb * 2**20 / B
            rows.append({"N": n, "MB": mb, "measured_ms": t * 1e3, "ring_ms": pred * 1e3, "ratio": t / pred})
    out["table"] = rows
    print(f"B (send/recv, best) = {B / 1e9:.2f} GB/s")
    print(f"{'N':>2} {'MB':>4} {'measured ms':>12} {'ring ms':>9} {'meas/ring':>9}")
    for r in rows:
        print(f"{r['N']:>2} {r['MB']:>4} {r['measured_ms']:>12.2f} {r['ring_ms']:>9.2f} {r['ratio']:>9.2f}")
    path = os.path.join(os.path.dirname(__file__), "allreduce_results.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("saved", path)


if __name__ == "__main__":
    main()
