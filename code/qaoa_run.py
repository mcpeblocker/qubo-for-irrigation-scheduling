"""QAOA for the irrigation QUBO: ideal statevector, Aer noise-model, and IBM
hardware execution.

The cost Hamiltonian is diagonal, so ideal simulation uses a direct numpy
statevector evolution (elementwise cost phases + single-qubit RX mixers);
a consistency check asserts it matches the Qiskit circuit that is sent to
noisy simulators / hardware.

Usage: python qaoa_run.py ideal|noise|hardware [tier]
"""
import json
import pathlib
import sys
import time

import numpy as np

from problem import build_instance, qubo_matrix, energy_all, to_ising, is_feasible

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
SHOTS = 4096

# 21-qubit p=3 costs ~30 min statevector time for no added narrative
DEPTHS = {"small": [1, 2, 3, 4, 5], "medium": [1, 2]}


# ---------- exact numpy QAOA simulator (diagonal cost Hamiltonian) ----------

class FastQAOA:
    def __init__(self, inst):
        self.inst = inst
        self.n = inst.n
        M, const = qubo_matrix(inst)
        self.E, _ = energy_all(M, const, self.n)          # physical energies
        self.E = self.E.astype(np.float64)
        h, J, offset = to_ising(M, const)
        self.scale = max(np.abs(h).max(), max(abs(v) for v in J.values()))
        self.hn = h / self.scale
        self.Jn = {k: v / self.scale for k, v in J.items()}
        self.phase = (self.E - offset) / self.scale        # normalized diagonal
        self.e_min, self.e_max = float(self.E.min()), float(self.E.max())
        self.i_opt = int(np.argmin(self.E))

    def state(self, params):
        p = len(params) // 2
        gammas, betas = params[:p], params[p:]
        n = self.n
        psi = np.full(2 ** n, 2 ** (-n / 2), dtype=np.complex128)
        for g, b in zip(gammas, betas):
            psi = psi * np.exp(-1j * g * self.phase)
            c, s = np.cos(b), -1j * np.sin(b)
            for q in range(n):
                psi = psi.reshape(2 ** (n - q - 1), 2, 2 ** q)
                a0 = psi[:, 0, :].copy()
                psi[:, 0, :] = c * a0 + s * psi[:, 1, :]
                psi[:, 1, :] = s * a0 + c * psi[:, 1, :]
                psi = psi.reshape(-1)
        return psi

    def expectation(self, params):
        probs = np.abs(self.state(params)) ** 2
        return float(probs @ self.E)

    def metrics(self, params, shots=SHOTS, n_rep=20, rng=None):
        probs = np.abs(self.state(params)) ** 2
        probs /= probs.sum()
        e_exp = float(probs @ self.E)
        rng = rng or np.random.default_rng(0)
        best = [float(self.E[rng.choice(len(probs), size=shots, p=probs)].min())
                for _ in range(n_rep)]
        return {
            "e_exp": e_exp,
            "ratio_exp": (self.e_max - e_exp) / (self.e_max - self.e_min),
            "p_opt": float(probs[self.i_opt]),
            "best_of_shots_mean": float(np.mean(best)),
            "best_of_shots_ratio": (self.e_max - np.mean(best)) / (self.e_max - self.e_min),
        }


def optimize(sim, p, n_restarts=5, maxiter=200, seed=0):
    """COBYLA from a linear-ramp init plus random restarts."""
    from scipy.optimize import minimize
    rng = np.random.default_rng(seed)
    ramp = np.concatenate([np.linspace(0.1, 0.8, p),      # gammas
                           np.linspace(0.8, 0.1, p)])     # betas
    starts = [ramp] + [rng.uniform(0, np.pi, 2 * p) for _ in range(n_restarts)]
    best = None
    for x0 in starts:
        res = minimize(sim.expectation, x0, method="COBYLA",
                       options={"maxiter": maxiter, "rhobeg": 0.3})
        if best is None or res.fun < best.fun:
            best = res
    return best.x, float(best.fun)


# ---------- Qiskit circuit (used for noise sim + hardware) ----------

def build_circuit(sim, params, measure=True):
    from qiskit import QuantumCircuit
    p = len(params) // 2
    gammas, betas = params[:p], params[p:]
    qc = QuantumCircuit(sim.n)
    qc.h(range(sim.n))
    for g, b in zip(gammas, betas):
        for (i, j), v in sim.Jn.items():
            qc.rzz(2 * g * v, i, j)
        for i in range(sim.n):
            if sim.hn[i]:
                qc.rz(2 * g * sim.hn[i], i)
        qc.rx(2 * b, range(sim.n))
    if measure:
        qc.measure_all()
    return qc


def counts_metrics(sim, counts):
    """Energy statistics of a bitstring histogram (qiskit big-endian keys)."""
    tot = sum(counts.values())
    es, ws, n_feas = [], [], 0
    p_opt = 0.0
    for key, c in counts.items():
        # qiskit keys read q_{n-1}...q_0 left to right; our index has
        # variable i at bit i, so idx = int(key, 2) and bits = reversed key
        idx = int(key, 2)
        bits = np.array([int(b) for b in key[::-1]])
        es.append(float(sim.E[idx]))
        ws.append(c)
        if is_feasible(sim.inst, bits):
            n_feas += c
        if idx == sim.i_opt:
            p_opt += c
    es, ws = np.array(es), np.array(ws)
    e_exp = float((es * ws).sum() / tot)
    return {
        "e_exp": e_exp,
        "ratio_exp": (sim.e_max - e_exp) / (sim.e_max - sim.e_min),
        "e_best": float(es.min()),
        "best_ratio": (sim.e_max - es.min()) / (sim.e_max - sim.e_min),
        "p_opt": p_opt / tot,
        "frac_feasible": n_feas / tot,
        "shots": tot,
    }


def check_consistency(sim, params):
    """Assert numpy fast simulator == Qiskit statevector on the built circuit."""
    from qiskit.quantum_info import Statevector
    qc = build_circuit(sim, params, measure=False)
    probs_qiskit = np.abs(Statevector(qc).data) ** 2
    probs_fast = np.abs(sim.state(params)) ** 2
    assert np.allclose(probs_qiskit, probs_fast, atol=1e-9), \
        "fast simulator disagrees with qiskit circuit"


# ---------- stages ----------

def run_ideal():
    # incremental save so downstream stages (noise/hardware) can start as
    # soon as the tier/depth they need is available
    path = RESULTS / "qaoa_ideal.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    for tier, depths in DEPTHS.items():
        inst = build_instance(tier)
        sim = FastQAOA(inst)
        if inst.n <= 12:  # consistency check cheap only for small
            check_consistency(sim, np.array([0.4, 0.7, 0.9, 0.3]))
            print(f"{tier}: fast-sim == qiskit-circuit check passed")
        out.setdefault(tier, {"n": inst.n, "e_min": sim.e_min,
                              "e_max": sim.e_max, "scale": sim.scale,
                              "depths": {}})
        for p in depths:
            if str(p) in out[tier]["depths"]:
                continue
            t0 = time.perf_counter()
            params, e = optimize(sim, p)
            m = sim.metrics(params)
            m["params"] = params.tolist()
            m["opt_time_s"] = time.perf_counter() - t0
            out[tier]["depths"][str(p)] = m
            path.write_text(json.dumps(out, indent=2))
            print(f"{tier} p={p}: ratio={m['ratio_exp']:.4f} "
                  f"P(opt)={m['p_opt']:.4f} best-of-{SHOTS}={m['best_of_shots_ratio']:.4f} "
                  f"({m['opt_time_s']:.0f}s)", flush=True)
    print("saved results/qaoa_ideal.json")


def _load_ideal_params(tier, p):
    ideal = json.loads((RESULTS / "qaoa_ideal.json").read_text())
    return np.array(ideal[tier]["depths"][str(p)]["params"])


def run_noise(tiers=("small", "medium")):
    """Aer simulation with the calibrated noise model of FakeFez -- a Heron
    r2 snapshot matching the ibm_fez hardware backend -- at the
    ideal-optimized parameters (parameter transfer)."""
    from qiskit import transpile
    from qiskit_aer import AerSimulator
    from qiskit_ibm_runtime.fake_provider import FakeFez

    backend = FakeFez()
    noisy = AerSimulator.from_backend(backend)
    ideal_ref = AerSimulator()  # noiseless shot-based reference
    path = RESULTS / "qaoa_noise.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    if out.get("backend") != backend.name:
        out = {"backend": backend.name}  # discard results from other backends
    for tier in tiers:
        inst = build_instance(tier)
        sim = FastQAOA(inst)
        out.setdefault(tier, {})
        for p in DEPTHS[tier][:3]:  # p=1..3 under noise
            if str(p) in out[tier]:
                continue
            params = _load_ideal_params(tier, p)
            qc = build_circuit(sim, params)
            tqc = transpile(qc, backend, optimization_level=3, seed_transpiler=7)
            depth2q = tqc.depth(lambda inst_: inst_.operation.num_qubits == 2)
            n2q = sum(1 for inst_ in tqc.data if inst_.operation.num_qubits == 2)
            t0 = time.perf_counter()
            counts = noisy.run(tqc, shots=SHOTS).result().get_counts()
            m = counts_metrics(sim, counts)
            m.update({"transpiled_depth": tqc.depth(), "depth_2q": depth2q,
                      "n_2q_gates": n2q,
                      "sim_time_s": time.perf_counter() - t0})
            # noiseless shot-based reference on the same transpiled circuit
            ref_counts = ideal_ref.run(tqc, shots=SHOTS).result().get_counts()
            m["ref_noiseless"] = counts_metrics(sim, ref_counts)
            out[tier][str(p)] = m
            path.write_text(json.dumps(out, indent=2))
            print(f"{tier} p={p} [{backend.name}]: ratio={m['ratio_exp']:.4f} "
                  f"(noiseless {m['ref_noiseless']['ratio_exp']:.4f}) "
                  f"P(opt)={m['p_opt']:.4f} 2q={n2q} depth2q={depth2q} "
                  f"({m['sim_time_s']:.0f}s)", flush=True)
    print("saved results/qaoa_noise.json")


def get_service_backend(name="ibm_fez"):
    """IBM runtime service + the paper's backend (fallback: least busy)."""
    from qiskit_ibm_runtime import QiskitRuntimeService
    token = (ROOT / "ibm_token.txt").read_text().strip()
    try:
        service = QiskitRuntimeService(channel="ibm_quantum_platform", token=token)
    except Exception as e:
        print(f"service init failed ({e}); trying saved account")
        service = QiskitRuntimeService()
    try:
        backend = service.backend(name)
    except Exception:
        backend = service.least_busy(operational=True, simulator=False)
    print(f"backend: {backend.name} ({backend.num_qubits}q)")
    return service, backend


def make_sampler(backend):
    """SamplerV2 with the paper's error-mitigation protocol (XY4 DD +
    gate/measurement twirling)."""
    from qiskit_ibm_runtime import SamplerV2
    sampler = SamplerV2(mode=backend)
    sampler.options.dynamical_decoupling.enable = True
    sampler.options.dynamical_decoupling.sequence_type = "XY4"
    sampler.options.twirling.enable_gates = True
    sampler.options.twirling.enable_measure = True
    return sampler


def job_usage_s(job):
    """Billed QPU seconds (None if the API does not report it)."""
    try:
        u = job.metrics().get("usage", {})
        return float(u.get("quantum_seconds") or u.get("seconds"))
    except Exception:
        return None


def calibration_ts(backend):
    try:
        return str(backend.properties().last_update_date)
    except Exception:
        return None


def run_hardware(tiers=("small",), depths=(1, 2)):
    """Submit tier circuits at ideal-transferred parameters to ibm_fez via
    SamplerV2 with DD + twirling; merge results into qaoa_hardware.json."""
    from qiskit import transpile

    _, backend = get_service_backend()
    cal = calibration_ts(backend)
    path = RESULTS / "qaoa_hardware.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    if "tiers" in out:  # migrate old layout (small-tier depths under "tiers")
        out["small"] = out.pop("tiers")
    out["backend"] = backend.name

    jobs = []
    for tier in tiers:
        inst = build_instance(tier)
        sim = FastQAOA(inst)
        for p in depths:
            params = _load_ideal_params(tier, p)
            qc = build_circuit(sim, params)
            tqc = transpile(qc, backend, optimization_level=3, seed_transpiler=7)
            n2q = sum(1 for i_ in tqc.data if i_.operation.num_qubits == 2)
            d2q = tqc.depth(lambda i_: i_.operation.num_qubits == 2)
            job = make_sampler(backend).run([tqc], shots=SHOTS)
            print(f"{tier} p={p}: job {job.job_id()} submitted "
                  f"(depth={tqc.depth()}, 2q gates={n2q})", flush=True)
            jobs.append((tier, sim, p, job, tqc.depth(), d2q, n2q))

    for tier, sim, p, job, depth, d2q, n2q in jobs:
        counts = job.result()[0].data.meas.get_counts()
        m = counts_metrics(sim, counts)
        m.update({"job_id": job.job_id(), "transpiled_depth": depth,
                  "depth_2q": d2q, "n_2q_gates": n2q, "shots": SHOTS,
                  "calibration": cal, "usage_s": job_usage_s(job)})
        entry = out.setdefault(tier, {}).get(str(p))
        if entry is None:
            out[tier][str(p)] = m
        else:  # repeat run (calibration-drift error bars): accumulate
            entry.setdefault("repeats", []).append(m)
        path.write_text(json.dumps(out, indent=2))
        print(f"{tier} p={p} [{backend.name}]: ratio={m['ratio_exp']:.4f} "
              f"P(opt)={m['p_opt']:.5f} best={m['best_ratio']:.4f} "
              f"feasible={m['frac_feasible']:.3f} usage={m['usage_s']}s",
              flush=True)
    print("saved results/qaoa_hardware.json")


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "ideal"
    args = sys.argv[2:]
    if stage == "ideal":
        run_ideal()
    elif stage == "noise":
        run_noise(tiers=tuple(args) or ("small", "medium"))
    elif stage == "hardware":
        run_hardware(tiers=tuple(a for a in args if not a.isdigit()) or ("small",),
                     depths=tuple(int(a) for a in args if a.isdigit()) or (1, 2))
    else:
        raise SystemExit(f"unknown stage {stage}")
