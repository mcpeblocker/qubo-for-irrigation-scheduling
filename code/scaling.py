"""Large-scale classical scaling study (paper Sec. on classical scaling).

Purpose: locate where -- if anywhere -- classical methods degrade
on the irrigation-QUBO family.

Ladder: n = 40 then scale 77/150/295/584 built from
SoilGrids soil at 24 field sites along the Urgench-Khiva corridor (see
fetch_scaling_soil.py) and the observed 2024 NASA POWER forcing.

Solvers per rung:
  * exact MIQP: Gurobi (size-limited pip license) or SCIP fallback on the
    *constrained* problem  min H_obj(x)  s.t.  sum x <= K, x binary --
    per Proposition 1 its optimum equals the penalized-QUBO optimum.
    Validated against exhaustive enumeration on the 11/21-variable tiers.
  * SA and GA on the penalized QUBO (n = n_x + slack bits), matched budget
    of 2e4 objective evaluations, 20 seeds -- identical protocol to the
    paper's Table I -- plus a 10x-budget GA sensitivity row.
  * greedy FAO-trigger rule (deterministic operational baseline).

Output: results/scaling.json with energies, gaps, wall-clock, solver
versions, and seeds.
"""
import json
import pathlib
import platform
import sys
import time

import numpy as np

from problem import build_instance, build_qubo, qubo_matrix, energy_all, is_feasible
from classical import greedy, sa_run, ga_run, gap

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

N_EVALS = 20_000
N_SEEDS = 20
MIQP_TIME_LIMIT = 900.0  # s per rung

RUNGS = ["large", "scale77", "scale150", "scale295", "scale584"]
VALIDATION = ["small", "medium"]  # rungs with enumeration ground truth


# ---------- exact MIQP solvers ----------

def solve_gurobi(inst, time_limit=MIQP_TIME_LIMIT):
    import gurobipy as gp
    from gurobipy import GRB
    l, Q, const = build_qubo(inst, include_budget=False)
    m = gp.Model("irrigation")
    m.Params.OutputFlag = 0
    m.Params.TimeLimit = time_limit
    m.Params.Threads = 0  # all cores
    x = m.addVars(inst.n_x, vtype=GRB.BINARY)
    obj = gp.quicksum(l[i] * x[i] for i in range(inst.n_x) if l[i]) \
        + gp.quicksum(v * x[i] * x[j] for (i, j), v in Q.items())
    m.setObjective(obj, GRB.MINIMIZE)
    m.addConstr(gp.quicksum(x[i] for i in range(inst.n_x)) <= inst.K)
    t0 = time.perf_counter()
    m.optimize()
    wall = time.perf_counter() - t0
    if m.SolCount == 0:
        return {"solver": f"gurobi {gp.gurobi.version()}", "status": int(m.Status),
                "time_s": wall, "e_best": None}
    xv = np.array([x[i].X for i in range(inst.n_x)]).round()
    return {"solver": "gurobi " + ".".join(map(str, gp.gurobi.version())),
            "status": int(m.Status),
            "optimal": m.Status == GRB.OPTIMAL,
            "e_best": float(m.ObjVal + const),
            "bound": float(m.ObjBound + const),
            "mip_gap": float(m.MIPGap) if m.SolCount else None,
            "time_s": wall,
            "n_events": int(xv.sum()),
            "x": xv.astype(int).tolist()}


def solve_scip(inst, time_limit=MIQP_TIME_LIMIT):
    from pyscipopt import Model, quicksum
    l, Q, const = build_qubo(inst, include_budget=False)
    m = Model("irrigation")
    m.hideOutput()
    m.setParam("limits/time", time_limit)
    x = [m.addVar(vtype="B") for _ in range(inst.n_x)]
    obj = quicksum(float(l[i]) * x[i] for i in range(inst.n_x) if l[i]) \
        + quicksum(float(v) * x[i] * x[j] for (i, j), v in Q.items())
    # SCIP needs an auxiliary variable for a quadratic objective
    t = m.addVar(vtype="C", lb=-1e12)
    m.addCons(obj <= t)
    m.setObjective(t, "minimize")
    m.addCons(quicksum(x) <= inst.K)
    t0 = time.perf_counter()
    m.optimize()
    wall = time.perf_counter() - t0
    if m.getNSols() == 0:
        return {"solver": f"scip {m.version()}", "status": m.getStatus(),
                "time_s": wall, "e_best": None}
    sol = m.getBestSol()
    xv = np.array([m.getSolVal(sol, xi) for xi in x]).round()
    return {"solver": f"scip {m.version()}",
            "status": m.getStatus(),
            "optimal": m.getStatus() == "optimal",
            "e_best": float(m.getObjVal() + const),
            "bound": float(m.getDualbound() + const),
            "time_s": wall,
            "n_events": int(xv.sum()),
            "x": xv.astype(int).tolist()}


def solve_exact_miqp(inst, time_limit=MIQP_TIME_LIMIT):
    try:
        return solve_gurobi(inst, time_limit)
    except Exception as e:
        print(f"  gurobi unavailable/failed ({type(e).__name__}: {e}); "
              f"falling back to SCIP", flush=True)
        return solve_scip(inst, time_limit)


# ---------- per-rung protocol ----------

def run_rung(tier, do_enum=False):
    inst = build_instance(tier)
    M, const = qubo_matrix(inst)
    out = {"tier": tier, "Z": inst.Z, "D": inst.D, "K": inst.K,
           "n_x": inst.n_x, "n": inst.n, "lam_B": inst.lam_B,
           "synthetic_zones": getattr(inst, "synthetic_zones", [])}
    print(f"--- {tier}: Z={inst.Z} D={inst.D} K={inst.K} n={inst.n} ---",
          flush=True)

    # exact MIQP on the constrained problem
    out["miqp"] = solve_exact_miqp(inst)
    e_ref = out["miqp"]["e_best"]
    print(f"  miqp[{out['miqp']['solver']}]: "
          f"E={'none' if e_ref is None else f'{e_ref:.1f}'} "
          f"optimal={out['miqp'].get('optimal')} "
          f"({out['miqp']['time_s']:.1f}s, events={out['miqp'].get('n_events')})",
          flush=True)

    # enumeration cross-validation where possible
    if do_enum and inst.n <= 24:
        E, _ = energy_all(M, const, inst.n)
        e_enum = float(E.min())
        out["enum_e_min"] = e_enum
        agree = abs(e_enum - e_ref) < 1e-6 * max(1, abs(e_enum))
        out["miqp_matches_enum"] = bool(agree)
        print(f"  enum: E={e_enum:.1f} miqp-match={agree}", flush=True)

    # greedy operational baseline
    gbits = greedy(inst)
    e_g = float(gbits.astype(np.float64) @ M @ gbits.astype(np.float64) + const)
    out["greedy"] = {"e": e_g, "feasible": bool(is_feasible(inst, gbits))}

    # SA / GA on the penalized QUBO, matched budget, 20 seeds
    for name, fn, evals in (("sa", sa_run, N_EVALS), ("ga", ga_run, N_EVALS),
                            ("ga_10x", ga_run, 10 * N_EVALS)):
        es, times = [], []
        for seed in range(N_SEEDS):
            rng = np.random.default_rng(seed)
            t0 = time.perf_counter()
            _, e = fn(M, const, inst.n, evals, rng)
            times.append(time.perf_counter() - t0)
            es.append(e)
        es = np.array(es)
        out[name] = {"n_evals": evals, "n_seeds": N_SEEDS,
                     "seeds": list(range(N_SEEDS)),
                     "es": es.tolist(),
                     "e_best": float(es.min()), "e_mean": float(es.mean()),
                     "e_std": float(es.std()),
                     "time_s_mean": float(np.mean(times))}
        print(f"  {name}: best={es.min():.1f} mean={es.mean():.1f} "
              f"({np.mean(times):.2f}s/seed)", flush=True)

    # reference optimum = best of everything seen (miqp may hit time limit)
    e_min = min([e for e in (e_ref, e_g, out["sa"]["e_best"],
                             out["ga"]["e_best"], out["ga_10x"]["e_best"])
                 if e is not None])
    out["e_min_ref"] = e_min
    out["miqp"]["proved_optimal"] = bool(out["miqp"].get("optimal")) and \
        abs(e_ref - e_min) < 1e-6 * max(1, abs(e_min))
    out["greedy"]["gap"] = gap(e_g, e_min)
    tol = 1e-6 * max(1, abs(e_min))
    for name in ("sa", "ga", "ga_10x"):
        es = np.array(out[name]["es"])
        out[name]["gap_best"] = gap(out[name]["e_best"], e_min)
        out[name]["gap_mean"] = gap(out[name]["e_mean"], e_min)
        out[name]["p_opt"] = float(np.mean(np.abs(es - e_min) < tol))
    return out


def main():
    meta = {"python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "n_evals": N_EVALS, "n_seeds": N_SEEDS,
            "miqp_time_limit_s": MIQP_TIME_LIMIT,
            "date": time.strftime("%Y-%m-%d")}
    path = RESULTS / "scaling.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    results["meta"] = meta

    only = sys.argv[1:] or (VALIDATION + RUNGS)
    for tier in only:
        if tier in results and tier != "meta":
            print(f"{tier}: cached, skipping", flush=True)
            continue
        results[tier] = run_rung(tier, do_enum=tier in VALIDATION)
        path.write_text(json.dumps(results, indent=2))
    print("saved results/scaling.json")


if __name__ == "__main__":
    main()
