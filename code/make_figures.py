"""Generate paper figures from results/*.json into paper/figures/."""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from problem import build_instance, A_DOSE, G_CAP

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIGS = ROOT / "paper" / "figures"
FIGS.mkdir(exist_ok=True)

plt.rcParams.update({"font.size": 9, "figure.dpi": 150,
                     "axes.spines.top": False, "axes.spines.right": False,
                     # embed TrueType (Type 42) fonts, not Type 3 -- required by
                     # IEEE PDF eXpress, which rejects Type 3 fonts.
                     "pdf.fonttype": 42, "ps.fonttype": 42})

classical = json.loads((RES / "classical.json").read_text())
ideal = json.loads((RES / "qaoa_ideal.json").read_text())
noise = json.loads((RES / "qaoa_noise.json").read_text()) if (RES / "qaoa_noise.json").exists() else None
hw = json.loads((RES / "qaoa_hardware.json").read_text()) if (RES / "qaoa_hardware.json").exists() else None
scaling = json.loads((RES / "scaling.json").read_text()) if (RES / "scaling.json").exists() else None


def gap(e, e_min):
    return 100 * (e - e_min) / abs(e_min)


def runs(entry):
    """Hardware entry plus its calibration-drift repeats."""
    return [entry] + entry.get("repeats", [])


def hw_mean(tier, p, key):
    return float(np.mean([r[key] for r in runs(hw[tier][str(p)])]))


# ---------------- Fig 1: depth scan (ratio + P_opt) ----------------
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.6))
for tier, marker in (("small", "o"), ("medium", "s")):
    d = ideal[tier]["depths"]
    ps = sorted(int(k) for k in d)
    axes[0].plot(ps, [d[str(p)]["ratio_exp"] for p in ps], marker + "-",
                 label=f"{tier} ($n={ideal[tier]['n']}$)")
    axes[1].semilogy(ps, [max(d[str(p)]["p_opt"], 1e-6) for p in ps],
                     marker + "-", label=f"{tier}")
for tier, ls in (("small", ":"), ("medium", "--")):
    sa_r = classical[tier]["sa"]["ratio_mean"]
    axes[0].axhline(sa_r, color="gray", ls=ls, lw=0.8)
axes[0].set_xlabel("QAOA depth $L$"); axes[0].set_ylabel(r"approx. ratio $r$")
axes[0].set_ylim(0.97, 1.001); axes[0].legend(frameon=False, fontsize=8)
axes[0].set_title("(a) energy expectation", fontsize=9)
axes[1].set_xlabel("QAOA depth $L$"); axes[1].set_ylabel(r"$P_{\mathrm{opt}}$")
axes[1].legend(frameon=False, fontsize=8)
axes[1].set_title("(b) probability of exact optimum", fontsize=9)
fig.tight_layout()
fig.savefig(FIGS / "fig_depth_scan.pdf", bbox_inches="tight")
print("fig_depth_scan.pdf")

# ---------------- Fig 2: solver comparison (optimality gap) ----------------
fig, ax = plt.subplots(figsize=(3.4, 2.6))
tiers = ["small", "medium"]
solvers = []  # (label, [gap per tier], color)
solvers.append(("Greedy (FAO rule)",
                [gap(classical[t]["greedy"]["e"], classical[t]["e_min"]) for t in tiers], "#b26a00"))
solvers.append(("SA (mean)",
                [gap(classical[t]["sa"]["e_mean"], classical[t]["e_min"]) for t in tiers], "#7a7a7a"))
solvers.append(("GA (mean)",
                [gap(classical[t]["ga"]["e_mean"], classical[t]["e_min"]) for t in tiers], "#3b7dd8"))
solvers.append((r"QAOA ideal $\langle H\rangle$ (best $p$)",
                [min(gap(v["e_exp"], classical[t]["e_min"])
                     for v in ideal[t]["depths"].values()) for t in tiers], "#7f3fbf"))
solvers.append(("QAOA ideal best-of-4096",
                [min(gap(v["best_of_shots_mean"], classical[t]["e_min"])
                     for v in ideal[t]["depths"].values()) for t in tiers], "#c13fbf"))
if noise:
    solvers.append(("QAOA noisy (FakeFez)",
                    [min(gap(v["e_exp"], classical[t]["e_min"])
                         for v in noise[t].values()) if t in noise else np.nan
                     for t in tiers], "#d84b3b"))
if hw:
    solvers.append((f"QAOA HW ({hw['backend']})",
                    [min(gap(np.mean([r["e_exp"] for r in runs(v)]),
                             classical[t]["e_min"])
                         for v in hw[t].values()) if t in hw else np.nan
                     for t in tiers], "#1f9e55"))
x = np.arange(len(tiers))
wdt = 0.8 / len(solvers)
for k, (label, vals, color) in enumerate(solvers):
    ax.bar(x + k * wdt, vals, wdt, label=label, color=color)
ax.set_xticks(x + 0.4 - wdt / 2)
ax.set_xticklabels([f"{t}\n($n={classical[t]['n']}$)" for t in tiers])
ax.set_ylabel("optimality gap (%)")
ax.set_yscale("symlog", linthresh=1.0)
ax.legend(frameon=False, fontsize=6.2, loc="upper left")
fig.tight_layout()
fig.savefig(FIGS / "fig_solvers.pdf", bbox_inches="tight")
print("fig_solvers.pdf")

# ---------------- Fig 3: moisture trajectories, optimal vs greedy ----------------
inst = build_instance("small")
weather = {z: pd.read_csv(ROOT / "data" / f"weather_z{z}.csv", index_col=0,
                          parse_dates=True) for z in (1, 2, 3)}

def trajectory(x_bits):
    xd = {v: int(x_bits[i]) for i, v in enumerate(inst.variables)}
    out = {}
    for z in (1, 2, 3):
        m, ms = inst.m0[z], []
        for d in range(1, inst.D + 1):
            day = inst.start + pd.Timedelta(days=d - 1)
            row = weather[z].loc[day]
            m += A_DOSE * xd.get((z, d), 0) + row["P_eff"] + G_CAP - row["ETc"]
            ms.append(m)
        out[z] = ms
    return out

x_opt = classical["small"]["exact"]["x_opt"]
x_greedy = classical["small"]["greedy"]["x"]
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.4), sharey=True)
days = np.arange(1, inst.D + 1)
colors = {1: "#3b7dd8", 2: "#d84b3b", 3: "#1f9e55"}
for ax, bits, title in ((axes[0], x_opt, "(a) exact optimum"),
                        (axes[1], x_greedy, "(b) greedy FAO rule")):
    tr = trajectory(bits)
    for z in (1, 2, 3):
        ax.plot(days, tr[z], "-o", ms=3, color=colors[z], label=f"zone {z}")
        ax.axhline(inst.target[z], color=colors[z], ls=":", lw=0.7)
        for i, v in enumerate(inst.variables):
            if v[0] == z and bits[i]:
                ax.axvline(v[1], color=colors[z], alpha=0.25, lw=3)
    ax.set_xlabel("day of rotation cycle (July 2024)")
    ax.set_title(title, fontsize=9)
axes[0].set_ylabel("available soil water $M_{z,d}$ (mm)")
axes[0].legend(frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig(FIGS / "fig_schedule.pdf", bbox_inches="tight")
print("fig_schedule.pdf")

# ---------------- Fig 4: noise/hardware degradation (small tier) ----------------
if noise or hw:
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    d = ideal["small"]["depths"]
    ps = sorted(int(k) for k in d)
    ax.plot(ps, [d[str(p)]["ratio_exp"] for p in ps], "o-", label="ideal statevector")
    if noise:
        pn = sorted(int(k) for k in noise["small"])
        ax.plot(pn, [noise["small"][str(p)]["ref_noiseless"]["ratio_exp"] for p in pn],
                "s--", label="transpiled, shot noise only")
        ax.plot(pn, [noise["small"][str(p)]["ratio_exp"] for p in pn],
                "^-", label="FakeFez (Heron r2) noise model")
    if hw:
        ph = sorted(int(k) for k in hw["small"])
        ax.errorbar(ph, [hw_mean("small", p, "ratio_exp") for p in ph],
                    yerr=[np.std([r["ratio_exp"] for r in runs(hw["small"][str(p)])])
                          for p in ph],
                    fmt="D-", capsize=2, label=f"QPU ({hw['backend']})")
    ax.set_xlabel("QAOA depth $L$"); ax.set_ylabel(r"approx. ratio $r$")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_noise.pdf", bbox_inches="tight")
    print("fig_noise.pdf")

# ---------------- Fig 5: classical scaling study ----------------
if scaling:
    rungs = [scaling[t] for t in ("small", "medium", "large", "scale77",
                                  "scale150", "scale295", "scale584")
             if t in scaling]
    ns = [r["n"] for r in rungs]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.5))
    ax = axes[0]
    for name, label, color, marker in (
            ("greedy", "Greedy (FAO rule)", "#b26a00", "v"),
            ("sa", r"SA ($2{\times}10^4$ evals)", "#7a7a7a", "o"),
            ("ga", r"GA ($2{\times}10^4$ evals)", "#3b7dd8", "s"),
            ("ga_10x", r"GA ($2{\times}10^5$ evals)", "#1f9e55", "^")):
        key = "gap" if name == "greedy" else "gap_mean"
        vals = [100 * r[name][key] for r in rungs]
        ax.plot(ns, [max(v, 1e-3) for v in vals], marker + "-", ms=4,
                color=color, label=label)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("problem size $n$ (variables)")
    ax.set_ylabel("mean optimality gap (%)")
    ax.set_title("(a) heuristics vs exact optimum", fontsize=9)
    ax.legend(frameon=False, fontsize=6.5)
    ax = axes[1]
    proved = [r["miqp"].get("proved_optimal") for r in rungs]
    times = [r["miqp"]["time_s"] for r in rungs]
    ax.plot([n for n, pr in zip(ns, proved) if pr],
            [t for t, pr in zip(times, proved) if pr], "o-",
            color="#7f3fbf", label="proven optimal")
    open_n = [n for n, pr in zip(ns, proved) if not pr]
    if open_n:
        ax.plot(open_n, [t for t, pr in zip(times, proved) if not pr],
                "x", ms=7, color="#d84b3b", label="time limit, no proof")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("problem size $n$ (variables)")
    ax.set_ylabel("exact-solver time (s)")
    ax.set_title("(b) MIQP time-to-optimality", fontsize=9)
    ax.legend(frameon=False, fontsize=6.5)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_scaling.pdf", bbox_inches="tight")
    print("fig_scaling.pdf")
