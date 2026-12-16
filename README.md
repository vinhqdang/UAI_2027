# Conformal prediction from label proportions: worst-case and sampling certificates

Code and manuscript for "Conformal Prediction from Label Proportions: From Worst-Case to Sampling Certificates" (UAI 2027 submission, `paper/`). The original design notes are in `docs/DESIGN.md`. Calibration data arrive as bags with
only label counts; the code computes worst-case and best-case bag coverage in closed
form (zeta transform over subsets of labels), a closed-form moment certificate that is valid
when each bag is a random sample from its own distribution, and an adaptive procedure that
selects conformal thresholds from the two.

## Layout

- `llpcp/worst_case.py`: bitmask utilities, zeta-transform worst/best counts, max-flow and brute-force cross-checks.
- `llpcp/methods.py`: the six threshold methods (oracle, pi_crc, pi_ucb, pseudo, soft, mixreg).
- `llpcp/sampling.py`: moment certificate, cross-fitted monotone-envelope selection (SC-CP, AC-CP) and the labeled reference.
- `llpcp/data.py`: dataset loading (OpenML, synthetic) and cached model probabilities.
- `llpcp/bags.py`: bag formation regimes (random, group, cluster, predclass, purity) and the calibration/test bag split.
- `llpcp/evaluate.py`: one repetition of the protocol for all methods.
- `llpcp/budget.py`: sensitivity-budget variant (PI-gamma) via Lagrangian duality over assignment problems.
- `experiments/run_main.py`: experiments E1 (main), E2 (bag size), E3 (purity), E5 (alpha), E6 (weak models) (`--exp`).
- `experiments/run_sampling.py`: E8 (main comparison), E9 (bag size), E10 (number of bags), E11 (replicated units), E12 (ablation), E13 (slack diagnostic), E14 (ACSIncome with states as units, same-unit and new-unit protocols) for the sampling certificates (`--exp main|nsweep|msweep|units|ablation|slack|acs`).
- `experiments/run_budget.py`: E7, sensitivity budget sweep.
- `experiments/run_leakage.py`: label-leakage analysis of bag regimes.
- `experiments/run_slack.py`: worst-case slack versus bag impurity at a fixed threshold.
- `experiments/run_timing.py`: experiment E4 (runtime of the bag counts).
- `experiments/paper_figures.py`: figures and LaTeX tables used in the manuscript.
- `tests/`: consistency tests (closed form vs max-flow vs enumeration; budget dual bound vs enumeration; certificate identities by simulation).

## Setup

```
pip install -r requirements.txt
```

Datasets are fetched from OpenML on first use and cached in `data_cache/` (git-ignored).

## Reproduce

```
# Tests
python -m pytest tests

# Experiments (100 repetitions by default)
python experiments/run_main.py --exp E1 --reps 100
python experiments/run_main.py --exp E2 --reps 100
python experiments/run_main.py --exp E3 --reps 100
python experiments/run_main.py --exp E5 --reps 100
python experiments/run_main.py --exp E6 --reps 100
python experiments/run_budget.py
python experiments/run_leakage.py
python experiments/run_slack.py
python experiments/run_timing.py
python experiments/run_sampling.py --exp main --reps 30 --out results/E8_sampling_main.csv
python experiments/run_sampling.py --exp nsweep --reps 10 --out results/E9_sampling_nsweep.csv
python experiments/run_sampling.py --exp msweep --reps 10 --out results/E10_sampling_msweep.csv
python experiments/run_sampling.py --exp units --reps 30
python experiments/run_sampling.py --exp ablation --reps 30
python experiments/run_sampling.py --exp slack --reps 10
python experiments/run_sampling.py --exp acs --reps 30

# Figures and tables
python experiments/paper_figures.py
python experiments/paper_figures.py sampling

# Manuscript
cd paper && latexmk -pdf main.tex
```

CSV outputs go to `results/`; figures to `paper/figures/`; LaTeX tables to
`paper/tables/` (the tables use `\textcolor`, so load `xcolor` in the paper preamble).

Smoke test with three repetitions: add `--reps 3 --out results/smoke`.

## Notes

- Model training uses a fixed 40% stratified split (seed 0); the pool is the remaining 60%.
- Repetitions reseed both bag formation and the calibration/test bag split.
- The UAI 2027 template has not been released; `paper/uai2027.cls` is the UAI 2026 class with the year updated and should be replaced by the official file.
- E2 and E3 use two datasets (Pendigits and Synthetic) by default; pass `--datasets` to change this.
