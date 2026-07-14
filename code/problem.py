"""Irrigation-scheduling QUBO built from Khorezm field data.

Implements exactly the formulation of paper/sec_problem_formulation.tex and
paper/app_derivation.tex: linear bucket dynamics -> quadratic stress ->
2-local QUBO with budget slack, spatial and timing penalties.
"""
import json
import pathlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

A_DOSE = 80.0      # net application depth, mm (~800 m3/ha furrow norm)
C_W = 1.0          # water cost per mm delivered (stress-units/mm)
P_DEPLETION = 0.65 # FAO-56 cotton depletion fraction
Z_ROOT = 1.0       # rooting depth, m
G_CAP = 1.5        # capillary rise mm/day (Forkutsa et al. 2009, Khorezm)
SOWING = pd.Timestamp("2024-04-15")

# FAO-33 yield-response factors mapped onto the FAO-56 stage timeline
# (ini 0-30 / dev 30-80 / mid 80-140 / late 140-195 days after sowing)
def ky_weight(das):
    if das < 80:
        return 0.2   # establishment + vegetative
    if das < 140:
        return 0.5   # flowering (mid-season)
    return 0.25      # yield formation / ripening


@dataclass
class Instance:
    name: str
    Z: int
    D: int
    start: pd.Timestamp
    windows: dict          # z -> sorted list of days (1-based)
    adjacency: list        # [(z, z'), ...]
    K: int                 # max irrigation events over horizon
    taw: dict              # z -> TAW mm
    m0: dict               # z -> initial available water mm
    target: dict           # z -> target mm (stage-independent level)
    w: dict = field(default_factory=dict)      # (z,d) -> stress weight
    delta: dict = field(default_factory=dict)  # (z,d) -> schedule-free deficit mm
    variables: list = field(default_factory=list)  # [(z,d), ...] QUBO order
    slack_coeffs: list = field(default_factory=list)
    lam_S: float = 0.0
    lam_T: float = 0.0
    lam_B: float = 0.0

    @property
    def n_x(self):
        return len(self.variables)

    @property
    def n(self):
        return self.n_x + len(self.slack_coeffs)


# tier -> (Z zones, D days, K events).  small/medium/large
# scaleN rungs (classical scaling study) extend
# the ladder with more zones along the canal and more rotation cycles.
TIERS = {
    "small":    (3, 7, 2),
    "medium":   (3, 14, 4),
    "large":    (3, 28, 8),
    "scale77":  (6, 28, 16),
    "scale150": (12, 28, 32),
    "scale295": (24, 28, 64),
    "scale584": (24, 56, 128),
}


def _staggered_windows(Z, D):
    """Staggered 3-day canal windows, one rotation per 7 days, zones grouped
    in branches of three (parallel distributaries): zone z at local offset
    (z-1) mod 3 opens on days w0 + 2q + 1 .. w0 + 2q + 3.  Reproduces the
    small/medium/large windows of the paper exactly for Z=3."""
    return {z: [w0 + 2 * ((z - 1) % 3) + d for w0 in range(0, D, 7)
                for d in (1, 2, 3)]
            for z in range(1, Z + 1)}


def _load_zone_data(Z=3):
    if Z <= 3:
        soil = {int(k): v for k, v in
                json.loads((DATA / "soil.json").read_text()).items()}
    else:
        soil = {int(k): v for k, v in
                json.loads((DATA / "soil_scaling.json").read_text()).items()
                if int(k) <= Z}
        assert len(soil) == Z, f"soil_scaling.json has {len(soil)} < {Z} zones"
    # all zones share the same MERRA-2 cell at this spatial scale: zones > 3
    # reuse the zone-1 forcing (heterogeneity comes from soil, as in the base
    # instances -- see sec_limitations)
    weather = {z: pd.read_csv(DATA / f"weather_z{min(z, 3) if z <= 3 else 1}.csv",
                              index_col=0, parse_dates=True)
               for z in range(1, Z + 1)}
    return soil, weather


def build_instance(tier="small", rng_synthetic=None):
    """Tiers: small (Z=3,D=7, 11 qubits), medium (Z=3,D=14, 21 qubits),
    large (Z=3,D=28, classical only), scaleN (classical scaling ladder)."""
    if tier not in TIERS:
        raise ValueError(tier)
    Z, D, K = TIERS[tier]
    soil, weather = _load_zone_data(Z)
    start = pd.Timestamp("2024-07-01")  # peak season rotation cycle
    windows = _staggered_windows(Z, D)

    zones = list(range(1, Z + 1))
    # synthetic fallback for zones whose SoilGrids pixel stayed masked:
    # sample from the observed distribution of the real zones (labeled)
    real = [soil[z] for z in zones if not soil[z].get("synthetic")]
    synthetic_zones = [z for z in zones if soil[z].get("synthetic")]
    if synthetic_zones:
        rng = rng_synthetic or np.random.default_rng(2024)
        for z in synthetic_zones:
            soil[z] = {k: float(rng.normal(np.mean([s[k] for s in real]),
                                           np.std([s[k] for s in real])))
                       for k in ("wv0033", "wv1500")}

    taw, m0, target = {}, {}, {}
    for z in zones:
        s = soil[z]
        taw[z] = (s["wv0033"] - s["wv1500"]) / 100.0 * Z_ROOT * 1000.0  # mm
        m0[z] = taw[z] - 0.6 * P_DEPLETION * taw[z]
        target[z] = (1 - P_DEPLETION / 2) * taw[z]

    inst = Instance(name=tier, Z=Z, D=D, start=start, windows=windows,
                    adjacency=[(z, z + 1) for z in zones[:-1]], K=K,
                    taw=taw, m0=m0, target=target)
    inst.synthetic_zones = synthetic_zones

    # forcing Phi and deficit delta from real daily data
    for z in zones:
        df = weather[z]
        phi = 0.0
        for d in range(1, D + 1):
            day = start + pd.Timedelta(days=d - 1)
            row = df.loc[day]
            phi += row["P_eff"] + G_CAP - row["ETc"]
            das = (day - SOWING).days
            inst.w[(z, d)] = ky_weight(das)
            inst.delta[(z, d)] = m0[z] + phi - target[z]

    inst.variables = [(z, d) for z in zones for d in inst.windows[z]]

    # slack register with bounded coefficients covering {0..K} exactly
    m = int(np.ceil(np.log2(K + 1)))
    inst.slack_coeffs = [2 ** k for k in range(m - 1)] + [K - 2 ** (m - 1) + 1]

    # penalty scales (see paper): lam_S/lam_T ~ one day of full-dose stress
    wbar = np.mean([inst.w[(z, d)] for z in zones for d in range(1, D + 1)])
    inst.lam_S = inst.lam_T = A_DOSE ** 2 * wbar
    return inst


def cumulative_kernels(inst, z, d_from):
    """S_{z,d'} and V_{z,d'} of the paper."""
    S = sum(inst.w[(z, d)] for d in range(d_from, inst.D + 1))
    V = sum(inst.w[(z, d)] * inst.delta[(z, d)] for d in range(d_from, inst.D + 1))
    return S, V


def build_qubo(inst, include_budget=True):
    """Return (linear l, symmetric-upper Q dict, constant) over n variables
    (decision vars then slack bits), per Appendix A coefficient tables.
    include_budget=False returns H_obj only (water + stress + spatial +
    timing) over the n_x decision variables -- used by the exact MIQP
    solver, which enforces the budget as a hard linear constraint."""
    a = A_DOSE
    nx = inst.n_x
    idx = {v: i for i, v in enumerate(inst.variables)}
    l = np.zeros(inst.n if include_budget else nx)
    Q = {}

    def addq(i, j, val):
        if i == j:
            l[i] += val
            return
        key = (min(i, j), max(i, j))
        Q[key] = Q.get(key, 0.0) + val

    const = 0.0
    # objective: water cost + stress
    for (z, d1) in inst.variables:
        S, V = cumulative_kernels(inst, z, d1)
        l[idx[(z, d1)]] += C_W * a + a ** 2 * S + 2 * a * V
    for z in range(1, inst.Z + 1):
        ds = inst.windows[z]
        for i1, d1 in enumerate(ds):
            for d2 in ds[i1 + 1:]:
                S2, _ = cumulative_kernels(inst, z, max(d1, d2))
                addq(idx[(z, d1)], idx[(z, d2)], 2 * a ** 2 * S2)
        for d in range(1, inst.D + 1):
            const += inst.w[(z, d)] * inst.delta[(z, d)] ** 2

    # spatial and timing penalties
    for (z, zp) in inst.adjacency:
        for d in set(inst.windows[z]) & set(inst.windows[zp]):
            addq(idx[(z, d)], idx[(zp, d)], inst.lam_S)
    for z in range(1, inst.Z + 1):
        for d in inst.windows[z]:
            if d + 1 in inst.windows[z]:
                addq(idx[(z, d)], idx[(z, d + 1)], inst.lam_T)

    # budget penalty weight from Proposition 1: since all objective pairwise
    # couplings are >= 0, removing one excess event raises H_obj by at most
    # max(0, -min_i l_i); lam_B beyond that certifies feasible optima.
    assert all(v >= 0 for v in Q.values()), "objective couplings must be >= 0"
    inst.lam_B = 1.1 * max(1.0, -l[:nx].min())
    if not include_budget:
        return l, Q, const

    # (sum x + sum c_k y_k - K)^2 expansion
    lam = inst.lam_B
    K = inst.K
    coeffs = [1.0] * nx + [float(c) for c in inst.slack_coeffs]
    for i, ci in enumerate(coeffs):
        l[i] += lam * ci * (ci - 2 * K)
        for j in range(i + 1, len(coeffs)):
            addq(i, j, 2 * lam * ci * coeffs[j])
    const += lam * K ** 2
    return l, Q, const


def qubo_matrix(inst):
    """Dense upper-triangular matrix form (diagonal = linear terms)."""
    l, Q, const = build_qubo(inst)
    M = np.diag(l)
    for (i, j), v in Q.items():
        M[i, j] = v
    return M, const


def energy_all(M, const, n):
    """Vectorized energies of all 2^n bitstrings (n <= 24). X stays float32
    (exact for 0/1); M stays float64 so energies keep full precision."""
    X = ((np.arange(2 ** n, dtype=np.int64)[:, None] >> np.arange(n)) & 1).astype(np.float32)
    return np.einsum("bi,ij,bj->b", X, M, X) + const, X


def direct_energy(inst, x_dict, slack_bits=None):
    """Physical evaluation of H (Eq. total) straight from the model --
    used to cross-check the QUBO coefficient tables."""
    a = A_DOSE
    E = 0.0
    for z in range(1, inst.Z + 1):
        cum = 0.0
        for d in range(1, inst.D + 1):
            cum += a * x_dict.get((z, d), 0)
            dev = cum + inst.delta[(z, d)]
            E += inst.w[(z, d)] * dev ** 2
    n_events = sum(x_dict.values())
    E += C_W * a * n_events
    for (z, zp) in inst.adjacency:
        for d in range(1, inst.D + 1):
            E += inst.lam_S * x_dict.get((z, d), 0) * x_dict.get((zp, d), 0)
    for z in range(1, inst.Z + 1):
        for d in range(1, inst.D):
            E += inst.lam_T * x_dict.get((z, d), 0) * x_dict.get((z, d + 1), 0)
    if slack_bits is None:
        slack_bits = []
    s = sum(c * b for c, b in zip(inst.slack_coeffs, slack_bits))
    E += inst.lam_B * (n_events + s - inst.K) ** 2
    return E


def bits_to_xdict(inst, bits):
    return {v: int(bits[i]) for i, v in enumerate(inst.variables)}


def is_feasible(inst, bits):
    return sum(bits[:inst.n_x]) <= inst.K


def to_ising(M, const):
    """QUBO (upper-tri M, diag=linear) -> Ising h, J, offset for x=(1-Z)/2."""
    n = M.shape[0]
    l = np.diag(M).copy()
    h = -l / 2.0
    J = {}
    offset = const + l.sum() / 2.0
    for i in range(n):
        for j in range(i + 1, n):
            q = M[i, j]
            if q == 0.0:
                continue
            J[(i, j)] = q / 4.0
            h[i] -= q / 4.0
            h[j] -= q / 4.0
            offset += q / 4.0
    return h, J, offset


def demo():
    """Self-check: QUBO tables == direct physical evaluation; slack covers
    {0..K}; Ising mapping preserves energies."""
    rng = np.random.default_rng(7)
    for tier in ("small", "medium"):
        inst = build_instance(tier)
        M, const = qubo_matrix(inst)
        assert sorted({sum(c * b for c, b in zip(inst.slack_coeffs, bits))
                       for bits in ((np.arange(2 ** len(inst.slack_coeffs))[:, None]
                                     >> np.arange(len(inst.slack_coeffs))) & 1)}) \
            == list(range(inst.K + 1)), "slack range wrong"
        h, J, off = to_ising(M, const)
        for _ in range(200):
            bits = rng.integers(0, 2, inst.n)
            e_qubo = bits @ M @ bits + const
            e_direct = direct_energy(inst, bits_to_xdict(inst, bits),
                                     bits[inst.n_x:])
            assert abs(e_qubo - e_direct) < 1e-6 * max(1, abs(e_direct)), \
                f"{tier}: QUBO {e_qubo} != direct {e_direct}"
            s = 1 - 2 * bits
            e_ising = off + sum(h[i] * s[i] for i in range(inst.n)) \
                + sum(v * s[i] * s[j] for (i, j), v in J.items())
            assert abs(e_ising - e_qubo) < 1e-6 * max(1, abs(e_qubo))
        print(f"{tier}: n={inst.n} ({inst.n_x} decision + "
              f"{len(inst.slack_coeffs)} slack), K={inst.K}, "
              f"lam_B={inst.lam_B:.0f} -- checks pass")


if __name__ == "__main__":
    demo()
