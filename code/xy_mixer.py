"""Constraint-preserving XY-mixer QAOA for the irrigation QUBO.

Idea (paper Sec. Results/Synthesis):
  * In the scarcity regime the budget binds: the Sum x <= K optimum has
    exactly K events (verified by enumeration at n=11/21 and by the exact
    MIQP solver on larger rungs).  So restrict the search to the
    weight-K manifold  B_K = {x in {0,1}^{n_x} : Sum x = K}.
  * Cost Hamiltonian: H_obj only (water + stress + spatial + timing) --
    the budget penalty AND its slack register disappear.  The interaction
    graph collapses from near-complete (all-to-all budget couplings) to
    the physical couplings: intra-zone moisture-memory cliques plus
    same-day spatial edges.
  * Mixer: ring of two-qubit XY rotations.  Each factor
        U_ij(beta) = exp(-i beta (X_i X_j + Y_i Y_j)/2)
    acts as identity on |00>,|11> and rotates the {|01>,|10>} block by
    [[cos b, -i sin b], [-i sin b, cos b]] -- it exchanges amplitude only
    between equal-weight strings, so EVERY sample is budget-feasible by
    construction (on noiseless devices).  The mixer layer is the ordered
    product over ring edges (even pairs then odd pairs then the seam);
    the ideal simulator applies exactly this product, so simulator and
    hardware circuit implement the *same* unitary -- no Trotter caveat.
  * Initial state: Dicke |D^{n_x}_K> (uniform over B_K), prepared with the
    deterministic Bartschi-Eidenbenz (2019) construction, verified below
    against the exact uniform superposition.

Usage: python xy_mixer.py ideal [tier ...]   -> results/qaoa_xy_ideal.json
       python xy_mixer.py resources          -> transpiled-gate-count table
"""
import itertools
import json
import pathlib
import sys
import time

import numpy as np

from problem import build_instance, build_qubo, to_ising

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
SHOTS = 4096
DEPTHS = {"small": [1, 2, 3], "medium": [1, 2]}


# ---------- weight-K subspace simulator ----------

class XYQAOA:
    def __init__(self, inst):
        self.inst = inst
        self.nx = inst.n_x
        self.K = inst.K
        # objective-only QUBO over decision variables (no budget, no slack)
        l, Q, const = build_qubo(inst, include_budget=False)
        M = np.diag(l)
        for (i, j), v in Q.items():
            M[i, j] = v
        self.M_obj, self.const = M, const

        # weight-K basis
        self.basis = list(itertools.combinations(range(self.nx), self.K))
        self.dim = len(self.basis)
        self.index = {b: i for i, b in enumerate(self.basis)}
        X = np.zeros((self.dim, self.nx))
        for i, ones in enumerate(self.basis):
            X[i, list(ones)] = 1.0
        self.X = X
        self.E = np.einsum("bi,ij,bj->b", X, M, X) + const   # physical energies
        self.e_min, self.e_max = float(self.E.min()), float(self.E.max())
        self.i_opt = int(np.argmin(self.E))
        self.x_opt = X[self.i_opt].astype(int)

        # Ising fields for the phase layer (same normalization role as the
        # standard ansatz: gamma multiplies H_C / scale)
        h, J, offset = to_ising(M, const)
        self.scale = max(np.abs(h).max(), max(abs(v) for v in J.values()))
        self.hn, self.Jn = h / self.scale, {k: v / self.scale for k, v in J.items()}
        self.phase = (self.E - offset) / self.scale

        # ring-mixer edge permutations: for edge (i,j), partner[s] = index of
        # basis state with bits i,j swapped (or s itself if bits equal)
        self.edges = self.ring_edges(self.nx)
        self.partner = []
        for (i, j) in self.edges:
            part = np.arange(self.dim)
            for s, ones in enumerate(self.basis):
                si, sj = i in ones, j in ones
                if si != sj:
                    swapped = tuple(sorted((set(ones) - {i, j}) |
                                           ({j} if si else {i})))
                    part[s] = self.index[swapped]
            self.partner.append(part)

    @staticmethod
    def ring_edges(n):
        """Brickwork ring: even pairs, odd pairs, seam."""
        edges = [(i, i + 1) for i in range(0, n - 1, 2)]
        edges += [(i, i + 1) for i in range(1, n - 1, 2)]
        if n > 2:
            edges.append((n - 1, 0))
        return edges

    def dicke(self):
        return np.full(self.dim, self.dim ** -0.5, dtype=np.complex128)

    def state(self, params):
        p = len(params) // 2
        gammas, betas = params[:p], params[p:]
        psi = self.dicke()
        c_ = np.cos
        for g, b in zip(gammas, betas):
            psi = psi * np.exp(-1j * g * self.phase)
            cb, sb = np.cos(b), -1j * np.sin(b)
            for part in self.partner:
                moved = part != np.arange(self.dim)
                pa = psi[part]
                psi = np.where(moved, cb * psi + sb * pa, psi)
        return psi

    def expectation(self, params):
        probs = np.abs(self.state(params)) ** 2
        return float(probs @ self.E)

    def metrics(self, params, shots=SHOTS, n_rep=20, rng=None):
        probs = np.abs(self.state(params)) ** 2
        probs /= probs.sum()
        e_exp = float(probs @ self.E)
        rng = rng or np.random.default_rng(0)
        best = [float(self.E[rng.choice(self.dim, size=shots, p=probs)].min())
                for _ in range(n_rep)]
        return {
            "e_exp": e_exp,
            "gap_exp": (e_exp - self.e_min) / abs(self.e_min),
            "p_opt": float(probs[self.i_opt]),
            "p_opt_uniform_subspace": 1.0 / self.dim,
            "enrichment_subspace": float(probs[self.i_opt] * self.dim),
            "best_of_shots_mean": float(np.mean(best)),
            "best_of_shots_gap": (np.mean(best) - self.e_min) / abs(self.e_min),
            "subspace_dim": self.dim,
        }


def optimize(sim, p, n_restarts=5, maxiter=200, seed=0):
    from scipy.optimize import minimize
    rng = np.random.default_rng(seed)
    ramp = np.concatenate([np.linspace(0.1, 0.8, p),
                           np.linspace(0.8, 0.1, p)])
    starts = [ramp] + [rng.uniform(0, np.pi, 2 * p) for _ in range(n_restarts)]
    best = None
    for x0 in starts:
        res = minimize(sim.expectation, x0, method="COBYLA",
                       options={"maxiter": maxiter, "rhobeg": 0.3})
        if best is None or res.fun < best.fun:
            best = res
    return best.x, float(best.fun)


# ---------- Qiskit circuit (hardware / consistency check) ----------

def dicke_circuit(n, k):
    """Deterministic Dicke-state preparation (Bartschi & Eidenbenz 2019)."""
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import RYGate
    qc = QuantumCircuit(n)
    for i in range(n - k, n):
        qc.x(i)

    def scs(l, m):
        # split & cyclic shift on qubits 0..l-1, up to m excitations
        qc.cx(l - 2, l - 1)
        qc.cry(2 * np.arccos(np.sqrt(1.0 / l)), l - 1, l - 2)
        qc.cx(l - 2, l - 1)
        for i in range(2, m + 1):
            qc.cx(l - i - 1, l - 1)
            qc.append(RYGate(2 * np.arccos(np.sqrt(i / l))).control(2),
                      [l - 1, l - i, l - i - 1])
            qc.cx(l - i - 1, l - 1)

    for l in range(n, 1, -1):
        scs(l, min(k, l - 1))
    return qc


def build_circuit(sim, params, measure=True):
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import XXPlusYYGate
    p = len(params) // 2
    gammas, betas = params[:p], params[p:]
    qc = QuantumCircuit(sim.nx)
    qc.compose(dicke_circuit(sim.nx, sim.K), inplace=True)
    for g, b in zip(gammas, betas):
        for (i, j), v in sim.Jn.items():
            qc.rzz(2 * g * v, i, j)
        for i in range(sim.nx):
            if sim.hn[i]:
                qc.rz(2 * g * sim.hn[i], i)
        for (i, j) in sim.edges:
            # XXPlusYY(theta) = exp(-i theta (XX+YY)/4); our U_ij(beta) has
            # (XX+YY)/2 -> theta = 2 beta
            qc.append(XXPlusYYGate(2 * b), [i, j])
    if measure:
        qc.measure_all()
    return qc


def check_consistency(sim, params):
    """Subspace simulator == full Qiskit statevector (incl. Dicke prep)."""
    from qiskit.quantum_info import Statevector
    # Dicke prep alone
    sv = Statevector(dicke_circuit(sim.nx, sim.K)).data
    full = np.zeros(2 ** sim.nx, dtype=np.complex128)
    for s, ones in enumerate(sim.basis):
        idx = sum(1 << q for q in ones)          # qubit q = bit q
        full[idx] = sim.dim ** -0.5
    assert np.allclose(np.abs(sv) ** 2, np.abs(full) ** 2, atol=1e-9), \
        "Dicke preparation is not the uniform weight-K superposition"

    # full circuit vs subspace evolution
    sv = Statevector(build_circuit(sim, params, measure=False)).data
    psi = sim.state(params)
    embedded = np.zeros(2 ** sim.nx, dtype=np.complex128)
    for s, ones in enumerate(sim.basis):
        embedded[sum(1 << q for q in ones)] = psi[s]
    # global phase may differ; compare via overlap
    ov = abs(np.vdot(sv, embedded))
    assert ov > 1 - 1e-9, f"circuit != subspace simulator (|<a|b>|={ov:.6f})"
    # leakage out of the subspace must be zero
    mask = np.ones(2 ** sim.nx, bool)
    for s, ones in enumerate(sim.basis):
        mask[sum(1 << q for q in ones)] = False
    leak = float((np.abs(sv) ** 2)[mask].sum())
    assert leak < 1e-9, f"feasibility leakage {leak}"


def counts_metrics(sim, counts):
    """Energy statistics of a hardware/noisy histogram over 2^{n_x} keys.

    Samples that leaked out of the weight-K manifold are scored with the
    penalized Hamiltonian at the *optimal* slack setting,
    H_obj + lam_B * max(0, N-K)^2 (slack absorbs N < K; cf. Prop. 1) --
    the same energy scale as the standard-ansatz metrics, so 'best' cannot
    be won by an infeasible string on objective-only energy."""
    lookup = {sum(1 << q for q in ones): s for s, ones in enumerate(sim.basis)}
    tot = sum(counts.values())
    n_feas = 0
    e_sum = 0.0
    e_best = np.inf
    e_best_feas = np.inf
    p_opt = 0.0
    lam_B = sim.inst.lam_B
    K = sim.K
    for key, c in counts.items():
        idx = int(key, 2)
        s = lookup.get(idx)
        if s is not None:
            n_feas += c
            e = float(sim.E[s])
            e_best_feas = min(e_best_feas, e)
            if s == sim.i_opt:
                p_opt += c
        else:  # leaked sample: penalized energy at optimal slack
            bits = np.array([int(b) for b in key[::-1]], dtype=float)
            e = float(bits @ sim.M_obj @ bits + sim.const) \
                + lam_B * max(0.0, bits.sum() - K) ** 2
        e_sum += e * c
        e_best = min(e_best, e)
    return {"e_exp": e_sum / tot,
            "gap_exp": (e_sum / tot - sim.e_min) / abs(sim.e_min),
            "e_best": e_best,
            "best_gap": (e_best - sim.e_min) / abs(sim.e_min),
            "e_best_feasible": None if n_feas == 0 else e_best_feas,
            "best_feasible_gap": None if n_feas == 0 else
                (e_best_feas - sim.e_min) / abs(sim.e_min),
            "p_opt": p_opt / tot,
            "frac_feasible": n_feas / tot,
            "shots": tot}


# ---------- stages ----------

def run_ideal(tiers=("small", "medium")):
    path = RESULTS / "qaoa_xy_ideal.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    for tier in tiers:
        inst = build_instance(tier)
        sim = XYQAOA(inst)
        # budget-binding check: the weight-K subspace optimum must equal the
        # full penalized-QUBO optimum (enumeration ground truth, n <= 24) --
        # otherwise restricting to Sum x = K would be unsound
        if inst.n <= 24:
            from problem import qubo_matrix, energy_all
            M, c = qubo_matrix(inst)
            e_full = float(energy_all(M, c, inst.n)[0].min())
            assert abs(sim.e_min - e_full) < 1e-6 * abs(e_full), \
                f"{tier}: subspace optimum {sim.e_min} != full optimum {e_full}"
            print(f"{tier}: weight-K optimum == enumerated optimum "
                  f"({sim.e_min:.1f}) -- budget binds", flush=True)
        if inst.n <= 12:
            check_consistency(sim, np.array([0.4, 0.7, 0.9, 0.3]))
            print(f"{tier}: subspace-sim == qiskit-circuit check passed")
        out.setdefault(tier, {"n_qubits": sim.nx, "K": inst.K,
                              "subspace_dim": sim.dim,
                              "e_min": sim.e_min, "e_max": sim.e_max,
                              "depths": {}})
        for p in DEPTHS[tier]:
            if str(p) in out[tier]["depths"]:
                continue
            t0 = time.perf_counter()
            params, e = optimize(sim, p)
            m = sim.metrics(params)
            m["params"] = params.tolist()
            m["opt_time_s"] = time.perf_counter() - t0
            out[tier]["depths"][str(p)] = m
            path.write_text(json.dumps(out, indent=2))
            print(f"{tier} p={p}: gap_exp={m['gap_exp']:.4f} "
                  f"P(opt)={m['p_opt']:.4f} (uniform {1/sim.dim:.4f}, "
                  f"enrich {m['enrichment_subspace']:.1f}x) "
                  f"best-of-{SHOTS} gap={m['best_of_shots_gap']:.4f} "
                  f"({m['opt_time_s']:.0f}s)", flush=True)
    print("saved results/qaoa_xy_ideal.json")


def run_resources():
    """Transpiled resource comparison vs the standard penalized ansatz."""
    from qiskit import transpile
    from qiskit_ibm_runtime.fake_provider import FakeFez
    import qaoa_run
    backend = FakeFez()
    ideal = json.loads((RESULTS / "qaoa_xy_ideal.json").read_text())
    std_ideal = json.loads((RESULTS / "qaoa_ideal.json").read_text())
    out = {}
    for tier in ("small", "medium"):
        inst = build_instance(tier)
        sim = XYQAOA(inst)
        std_sim = qaoa_run.FastQAOA(inst)
        out[tier] = {}
        for p in DEPTHS[tier]:
            row = {}
            for name, qc in (
                ("xy", build_circuit(sim,
                        np.array(ideal[tier]["depths"][str(p)]["params"]))),
                ("std", qaoa_run.build_circuit(std_sim,
                        np.array(std_ideal[tier]["depths"][str(p)]["params"]))),
            ):
                tqc = transpile(qc, backend, optimization_level=3,
                                seed_transpiler=7)
                row[name] = {
                    "n_qubits": qc.num_qubits,
                    "depth": tqc.depth(),
                    "depth_2q": tqc.depth(lambda i: i.operation.num_qubits == 2),
                    "n_2q": sum(1 for i in tqc.data
                                if i.operation.num_qubits == 2)}
            out[tier][str(p)] = row
            print(f"{tier} p={p}: XY {row['xy']['n_2q']} 2q "
                  f"(depth2q {row['xy']['depth_2q']}) vs STD "
                  f"{row['std']['n_2q']} 2q (depth2q {row['std']['depth_2q']})",
                  flush=True)
    (RESULTS / "qaoa_xy_resources.json").write_text(json.dumps(out, indent=2))
    print("saved results/qaoa_xy_resources.json")


def run_hardware(jobs_spec=(("small", 3), ("medium", 2))):
    """Run the XY ansatz on ibm_fez at ideal-transferred parameters, same
    error-mitigation protocol as the standard runs (XY4 DD + twirling)."""
    from qiskit import transpile
    from qaoa_run import (get_service_backend, make_sampler, job_usage_s,
                          calibration_ts)

    _, backend = get_service_backend()
    cal = calibration_ts(backend)
    ideal = json.loads((RESULTS / "qaoa_xy_ideal.json").read_text())
    path = RESULTS / "qaoa_xy_hardware.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    out["backend"] = backend.name

    jobs = []
    for tier, p in jobs_spec:
        inst = build_instance(tier)
        sim = XYQAOA(inst)
        params = np.array(ideal[tier]["depths"][str(p)]["params"])
        tqc = transpile(build_circuit(sim, params), backend,
                        optimization_level=3, seed_transpiler=7)
        n2q = sum(1 for i_ in tqc.data if i_.operation.num_qubits == 2)
        d2q = tqc.depth(lambda i_: i_.operation.num_qubits == 2)
        job = make_sampler(backend).run([tqc], shots=SHOTS)
        print(f"XY {tier} p={p}: job {job.job_id()} submitted "
              f"(depth={tqc.depth()}, 2q gates={n2q})", flush=True)
        jobs.append((tier, sim, p, job, tqc.depth(), d2q, n2q))

    for tier, sim, p, job, depth, d2q, n2q in jobs:
        counts = job.result()[0].data.meas.get_counts()
        m = counts_metrics(sim, counts)
        m.update({"job_id": job.job_id(), "transpiled_depth": depth,
                  "depth_2q": d2q, "n_2q_gates": n2q,
                  "calibration": cal, "usage_s": job_usage_s(job)})
        entry = out.setdefault(tier, {}).get(str(p))
        if entry is None:
            out[tier][str(p)] = m
        else:  # repeat run: accumulate
            entry.setdefault("repeats", []).append(m)
        path.write_text(json.dumps(out, indent=2))
        print(f"XY {tier} p={p} [{backend.name}]: gap_exp={m['gap_exp']:.3f} "
              f"P(opt)={m['p_opt']:.5f} best_gap={m['best_gap']:.4f} "
              f"feasible={m['frac_feasible']:.3f} usage={m['usage_s']}s",
              flush=True)
    print("saved results/qaoa_xy_hardware.json")


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "ideal"
    if stage == "ideal":
        run_ideal(tuple(sys.argv[2:]) or ("small", "medium"))
    elif stage == "resources":
        run_resources()
    elif stage == "hardware":
        args = sys.argv[2:]
        spec = [(args[i], int(args[i + 1])) for i in range(0, len(args), 2)] \
            or [("small", 3), ("medium", 2)]
        run_hardware(spec)
    else:
        raise SystemExit(f"unknown stage {stage}")
