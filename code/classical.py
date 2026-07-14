"""Classical baselines for the irrigation QUBO: exact enumeration, FAO-style
greedy scheduling, simulated annealing, and a genetic algorithm (the
literature-standard metaheuristic for irrigation scheduling). SA and GA get
a matched budget of objective evaluations.
"""
import json
import pathlib
import time

import numpy as np

from problem import (A_DOSE, G_CAP, build_instance, qubo_matrix, energy_all,
                     is_feasible, bits_to_xdict, direct_energy)

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

N_EVALS = 20_000   # matched metaheuristic budget
N_SEEDS = 20


def solve_exact(inst, M, const):
    """Global optimum by vectorized enumeration (n <= 24). float32 scan to
    locate extrema, float64 re-evaluation for reported energies."""
    E, X = energy_all(M, const, inst.n)
    i_min, i_max = int(np.argmin(E)), int(np.argmax(E))
    x_min = X[i_min].astype(np.float64)
    x_max = X[i_max].astype(np.float64)
    return {"e_min": float(x_min @ M @ x_min + const),
            "e_max": float(x_max @ M @ x_max + const),
            "x_opt": X[i_min].astype(int).tolist(),
            "feasible": bool(is_feasible(inst, X[i_min]))}


def greedy(inst):
    """FAO-style farm-manager rule: each day irrigate the zone (if its canal
    window is open, budget remains, and no adjacent zone is watered today)
    whose depletion exceeds the readily-available-water trigger; pick the
    most depleted first. One zone per day (offtake capacity)."""
    import pandas as pd
    x = {}
    events = 0
    m = dict(inst.m0)
    zones = list(range(1, inst.Z + 1))
    # zones beyond 3 share the zone-1 forcing (same MERRA-2 cell; see
    # problem._load_zone_data)
    weather = {z: pd.read_csv(ROOT / "data" / f"weather_z{z if z <= 3 else 1}.csv",
                              index_col=0, parse_dates=True) for z in zones}
    p = 0.65
    for d in range(1, inst.D + 1):
        day = inst.start + pd.Timedelta(days=d - 1)
        # candidate zones below the RAW trigger level; one offtake per day
        # per branch of three zones (parallel distributaries for Z > 3;
        # identical to the original single-branch rule for Z = 3)
        cands = [(inst.taw[z] * (1 - p) - m[z], z) for z in zones
                 if d in inst.windows[z] and m[z] < inst.taw[z] * (1 - p)]
        by_branch = {}
        for depl, z in cands:
            b = (z - 1) // 3
            if b not in by_branch or (depl, z) > by_branch[b]:
                by_branch[b] = (depl, z)
        for _, z_star in sorted(by_branch.values(), reverse=True):
            if events >= inst.K:
                break
            x[(z_star, d)] = 1
            events += 1
            m[z_star] += A_DOSE
        for z in zones:
            row = weather[z].loc[day]
            m[z] += row["P_eff"] + G_CAP - row["ETc"]
    bits = np.array([x.get(v, 0) for v in inst.variables] +
                    [0] * len(inst.slack_coeffs))
    # choose slack to zero the budget penalty (free classically)
    rem = inst.K - int(bits[:inst.n_x].sum())
    for k in range(len(inst.slack_coeffs) - 1, -1, -1):
        if inst.slack_coeffs[k] <= rem:
            bits[inst.n_x + k] = 1
            rem -= inst.slack_coeffs[k]
    return bits


def sa_run(M, const, n, n_evals, rng, t0=None, tf_frac=1e-3):
    """Single-flip Metropolis with geometric cooling on the QUBO."""
    bits = rng.integers(0, 2, n)
    e = bits @ M @ bits + const
    Msym = M + M.T  # for delta computation; diag handled separately
    diag = np.diag(M)
    if t0 is None:
        # calibrate T0 to typical uphill move size
        deltas = []
        for _ in range(50):
            i = rng.integers(n)
            d_e = (1 - 2 * bits[i]) * (diag[i] + Msym[i] @ bits - Msym[i, i] * bits[i])
            deltas.append(abs(d_e))
        t0 = 2 * np.mean(deltas) + 1e-9
    tf = t0 * tf_frac
    best, e_best = bits.copy(), e
    for step in range(n_evals):
        T = t0 * (tf / t0) ** (step / max(n_evals - 1, 1))
        i = rng.integers(n)
        d_e = (1 - 2 * bits[i]) * (diag[i] + Msym[i] @ bits - Msym[i, i] * bits[i])
        if d_e <= 0 or rng.random() < np.exp(-d_e / T):
            bits[i] ^= 1
            e += d_e
            if e < e_best:
                best, e_best = bits.copy(), e
    return best, float(e_best)


def ga_run(M, const, n, n_evals, rng, pop_size=50, p_mut=None, elite=2):
    """Tournament GA with uniform crossover on the full QUBO bitstring."""
    p_mut = p_mut or 1.0 / n
    pop = rng.integers(0, 2, (pop_size, n))
    def evaluate(P):
        return np.einsum("bi,ij,bj->b", P, M, P) + const
    E = evaluate(pop)
    evals = pop_size
    best_i = np.argmin(E)
    best, e_best = pop[best_i].copy(), float(E[best_i])
    while evals < n_evals:
        # tournament selection (size 3)
        idx = rng.integers(pop_size, size=(pop_size, 3))
        winners = idx[np.arange(pop_size), np.argmin(E[idx], axis=1)]
        parents = pop[winners]
        # uniform crossover between consecutive parent pairs
        mask = rng.random((pop_size // 2, n)) < 0.5
        a, b = parents[0::2], parents[1::2]
        children = np.concatenate([np.where(mask, a, b), np.where(mask, b, a)])
        # mutation
        children ^= (rng.random(children.shape) < p_mut).astype(children.dtype)
        # elitism
        order = np.argsort(E)
        children[:elite] = pop[order[:elite]]
        pop = children
        E = evaluate(pop)
        evals += pop_size
        i = np.argmin(E)
        if E[i] < e_best:
            best, e_best = pop[i].copy(), float(E[i])
    return best, float(e_best)


def approx_ratio(e, e_min, e_max):
    return (e_max - e) / (e_max - e_min)


def gap(e, e_min):
    """Relative optimality gap vs the best-known/exact optimum."""
    return (e - e_min) / abs(e_min)


def run_tier(tier, exact_ok=True):
    inst = build_instance(tier)
    M, const = qubo_matrix(inst)
    out = {"tier": tier, "n": inst.n, "n_x": inst.n_x, "K": inst.K,
           "lam_B": inst.lam_B, "lam_S": inst.lam_S}

    if exact_ok:
        t0 = time.perf_counter()
        ex = solve_exact(inst, M, const)
        ex["time_s"] = time.perf_counter() - t0
        out["exact"] = ex
        e_min, e_max = ex["e_min"], ex["e_max"]
    else:
        # provisional best-known: long SA (10x budget, 10 restarts); tightened
        # below to the min over every solver run on this tier
        rng = np.random.default_rng(123)
        e_ref = min(sa_run(M, const, inst.n, 10 * N_EVALS, rng)[1]
                    for _ in range(10))
        E_rand = np.array([b @ M @ b for b in
                           np.random.default_rng(0).integers(0, 2, (2000, inst.n))]) + const
        e_min, e_max = e_ref, float(E_rand.max())
        out["reference"] = {"e_sa_long": e_ref, "e_max_sampled": e_max}

    # greedy (deterministic)
    t0 = time.perf_counter()
    gbits = greedy(inst)
    tg = time.perf_counter() - t0
    e_g = float(gbits.astype(np.float64) @ M @ gbits.astype(np.float64) + const)
    out["greedy"] = {"e": e_g,
                     "feasible": bool(is_feasible(inst, gbits)), "time_s": tg,
                     "x": gbits.astype(int).tolist()}

    for name, fn in (("sa", sa_run), ("ga", ga_run)):
        es, times = [], []
        for seed in range(N_SEEDS):
            rng = np.random.default_rng(seed)
            t0 = time.perf_counter()
            _, e = fn(M, const, inst.n, N_EVALS, rng)
            times.append(time.perf_counter() - t0)
            es.append(e)
        out[name] = {"es": es, "time_s_mean": float(np.mean(times)),
                     "n_evals": N_EVALS, "n_seeds": N_SEEDS}

    # best-known = min over everything; then derive ratios/gaps/p_opt
    e_min = min([e_min, e_g] + out["sa"]["es"] + out["ga"]["es"])
    out["e_min"], out["e_max"] = e_min, e_max
    out["greedy"]["ratio"] = approx_ratio(e_g, e_min, e_max)
    out["greedy"]["gap"] = gap(e_g, e_min)
    for name in ("sa", "ga"):
        es = np.array(out[name].pop("es"))
        out[name].update({
            "e_best": float(es.min()), "e_mean": float(es.mean()),
            "e_std": float(es.std()),
            "ratio_best": approx_ratio(es.min(), e_min, e_max),
            "ratio_mean": approx_ratio(es.mean(), e_min, e_max),
            "gap_best": gap(es.min(), e_min), "gap_mean": gap(es.mean(), e_min),
            "p_opt": float(np.mean(np.abs(es - e_min) < 1e-6 * max(1, abs(e_min)))),
        })
    return out


def main():
    results = {}
    for tier, exact_ok in (("small", True), ("medium", True), ("large", False)):
        print(f"--- {tier} ---", flush=True)
        results[tier] = run_tier(tier, exact_ok)
        for k in ("exact", "reference", "greedy", "sa", "ga"):
            if k in results[tier]:
                print(f"  {k}: {json.dumps({kk: vv for kk, vv in results[tier][k].items() if kk != 'x' and kk != 'x_opt'}, default=str)[:200]}")
    (RESULTS / "classical.json").write_text(json.dumps(results, indent=2))
    print("saved results/classical.json")


if __name__ == "__main__":
    main()
