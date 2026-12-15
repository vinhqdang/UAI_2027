# Conformal prediction from label proportions via partial identification

Code for the experiments in `docs/DESIGN.md`. Calibration data arrive as bags with
only label counts; the code computes worst-case and best-case bag coverage in closed
form (zeta transform over subsets of labels) and selects conformal thresholds from it.

## Layout

- `llpcp/worst_case.py`: bitmask utilities, zeta-transform worst/best counts, max-flow and brute-force cross-checks.
- `llpcp/methods.py`: the six threshold methods (oracle, pi_crc, pi_ucb, pseudo, soft, mixreg).
- `llpcp/data.py`: dataset loading (OpenML, synthetic) and cached model probabilities.
- `llpcp/bags.py`: bag formation regimes (random, cluster, predclass, purity) and the calibration/test bag split.
- `llpcp/evaluate.py`: one repetition of the protocol for all methods.
- `experiments/run_main.py`: experiments E1, E2, E3, E5 (`--exp`).
- `experiments/run_timing.py`: experiment E4 (runtime of the bag counts).
- `experiments/make_figures.py`: PDF figures and LaTeX table snippets.
- `tests/test_worst_case.py`: consistency tests.

## Setup

```
pip install -r requirements.txt
```

Datasets are fetched from OpenML on first use and cached in `data_cache/` (git-ignored).

## Reproduce

```
# Tests
python -m tests.test_worst_case

# Experiments (100 repetitions by default)
python experiments/run_main.py --exp E1 --reps 100
python experiments/run_main.py --exp E2 --reps 100
python experiments/run_main.py --exp E3 --reps 100
python experiments/run_main.py --exp E5 --reps 100
python experiments/run_timing.py

# Figures and tables
python experiments/make_figures.py
```

CSV outputs go to `results/`; figures to `paper/figures/`; LaTeX tables to
`paper/tables/` (the tables use `\textcolor`, so load `xcolor` in the paper preamble).

Smoke test with three repetitions: add `--reps 3 --out results/smoke`.

## Notes

- Model training uses a fixed 40% stratified split (seed 0); the pool is the remaining 60%.
- Repetitions reseed both bag formation and the calibration/test bag split.
- E2 and E3 use two datasets (Pendigits and Synthetic) by default; pass `--datasets` to change this.
