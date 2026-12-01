"""Section 2 · autoscaling policies.  YOU EDIT THIS FILE (policy_queue).

A policy is called every DECIDE_EVERY seconds with an observation and a dict it may use
as memory. It returns the number of workers it wants (the controller clamps to [MIN, MAX]).

    Obs fields:
      t            seconds since start
      waiting      tasks in the queue, not started
      running      tasks being served right now
      ready        workers that finished cold start and take work
      starting     workers still in cold start (they cost money, serve nothing)
      cpu          mean CPU utilisation of ready workers, 0..1
      cold_s       cold start of one worker, seconds (from your Section 1 result)
      capacity     tasks/s one ready worker can serve
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_WORKERS, MAX_WORKERS = 1, 16
DECIDE_EVERY = 5


@dataclass
class Obs:
    t: float
    waiting: int
    running: int
    ready: int
    starting: int
    cpu: float
    cold_s: float
    capacity: float


def policy_cpu(obs: Obs, mem: dict) -> int:
    """Baseline, shaped like the Kubernetes HPA: desired = ceil(current * metric / target),
    tolerance 10 %, scale-down only after the recommendation has stayed lower for 30 s."""
    target, tol, window = 0.60, 0.10, 30
    current = obs.ready + obs.starting
    ratio = obs.cpu / target
    desired = current if abs(ratio - 1) <= tol else math.ceil(current * ratio)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


def policy_queue(obs: Obs, mem: dict) -> int:
    """Scale on the work that is waiting, not on CPU.

    desired (ready + starting) = workers for the current arrival rate at ~80 % utilisation
                                 + workers to clear the backlog within one cold start.
    The controller counts starting workers in `current`, so returning a total never double-counts
    capacity that is already on its way. Scale-down waits until the lower recommendation has held
    for one cold start, so a short dip does not make us pay the cold start again.
    """
    target_util = 0.8
    # arrivals over the last interval ~= what was served + how much the queue grew
    prev = mem.get("waiting", 0)
    rate = max(0.0, obs.running + (obs.waiting - prev) / DECIDE_EVERY)
    mem["waiting"] = obs.waiting
    lam = mem["lam"] = 0.5 * rate + 0.5 * mem.get("lam", rate)          # smooth Poisson noise
    horizon = max(DECIDE_EVERY, obs.cold_s)                              # new workers help only after cold_s
    need = lam / (obs.capacity * target_util) + obs.waiting / (obs.capacity * horizon)
    desired = max(MIN_WORKERS, math.ceil(need))

    current = obs.ready + obs.starting
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= obs.cold_s]
    if desired < current:
        desired = min(current, max(d for _, d in hist))
    return desired


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
