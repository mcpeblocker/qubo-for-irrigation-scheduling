# A Physics-Grounded QUBO Encoding of Irrigation Scheduling for QAOA

QUBO formulation of rotational irrigation scheduling evaluated for a cotton
district in Khorezm, Uzbekistan, benchmarked from exact enumeration and
exact MIQP through classical heuristics to QAOA on IBM quantum hardware,
plus a constraint-preserving XY-mixer variant and a classical scaling
study to n=584 variables.

## Project map

- `paper/` - the manuscript and figures
- `code/` - the source code used for experiments and evaluation
- `data/` - the raw and processed data used for the study
- `results/` — output for the benchmarking experiments, including QPU performance and classical results

## Pipeline

```
pip install -r code/requirements.txt

python code/fetch_data.py      # NASA POWER + SoilGrids -> data/  (observed data)
python code/fetch_scaling_soil.py  # SoilGrids at 24 sites -> data/soil_scaling.json
python code/problem.py         # self-check: QUBO tables == physical model == Ising
python code/classical.py       # exact / greedy / SA / GA          -> results/classical.json
python code/scaling.py         # MIQP (Gurobi/SCIP) + SA/GA ladder -> results/scaling.json
python code/qaoa_run.py ideal  # statevector QAOA, p<=5            -> results/qaoa_ideal.json
python code/qaoa_run.py noise  # FakeFez (Heron r2) noise model    -> results/qaoa_noise.json
python code/qaoa_run.py hardware [tier] [p ...]  # IBM QPU         -> results/qaoa_hardware.json
python code/xy_mixer.py ideal      # XY-mixer subspace QAOA        -> results/qaoa_xy_ideal.json
python code/xy_mixer.py resources  # XY vs std transpiled costs    -> results/qaoa_xy_resources.json
python code/xy_mixer.py hardware [tier p ...]  # XY on IBM QPU     -> results/qaoa_xy_hardware.json
python code/make_figures.py    # -> paper/figures/*.pdf
python code/make_table.py      # -> paper/tab_results.tex
```

Paper sources are under `paper/` (RevTeX 4.2); compile with
`tectonic paper/main.tex` or any pdflatex+bibtex toolchain.

`ibm_token.txt` (IBM Quantum Platform API token) is required only for the
hardware stage - `python code/qaoa_run.py hardware` requires it.

## Data provenance

- NASA POWER daily agroclimatology (MERRA-2), 2024 season, three field
  coordinates near Urgench — raw API responses under `data/raw/`
- ISRIC SoilGrids 2.0 field capacity / wilting point at the same sites
- FAO-56 cotton crop coefficients and depletion fraction (published values)
- Capillary rise from Forkutsa et al. 2009 Khorezm field measurements
- Canal rotation windows per documented WCA practice (ADB TA-9526; Veldwisch 2008)
