# Monte Carlo Simulation and Variance Reduction for Counterparty Credit Exposure

Final project repository for **CSI 4103: Great Algorithms** (University of Ottawa, Instructor: Prof. Andrej Bogdanov).

## Repository Contents

- `report/report.pdf`: Compiled 15-page final report.
- `report/report.tex`: LaTeX source for the report.
- `report/experiments.py`: Standalone Python/NumPy/SciPy benchmark suite generating exact Black-Scholes verification moments, the 64-scenario worked example, single-date (`M=1`) and 20-date (`M=20`) CVA benchmarks, finite-sample OLS bias tests (`R=50,000`), fair 9-round interleaved wall-clock efficiency measurements, naive vs. pair-regressed (`AV -> CV`) composability benchmarks, and deep out-of-the-money importance sampling verification.
- `report/results.json`: Deterministic verified output produced by `report/experiments.py`.
- `report/generate_figures.py`: Generates publication vector figures `fig1_worked_cv.pdf`, `fig2_convergence_efficiency.pdf`, and `fig3_failure_modes.pdf` directly from `report/results.json`.
- `monte-carlo-simulations/`: Browser-based single-date interactive visualization and JS model verification (`verify-model.mjs`) used during the December 2 presentation.
- `monte-carlo-animations/`: Rendered MP4 and GIF animations from the presentation.

## Reproducing All Results and the PDF

### Using Nix (Recommended)

Enter the pinned reproducible shell (Python 3 with `numpy`, `scipy`, `matplotlib`, plus `tectonic`, `nodejs`, and `poppler-utils`):

```bash
nix develop
```

### Commands

Inside `nix develop` (or any Python 3 environment with `numpy`, `scipy`, `matplotlib`, and `tectonic`):

```bash
python3 report/experiments.py        # writes all verified metrics to report/results.json
python3 report/generate_figures.py   # builds fig1_worked_cv.pdf .. fig3_failure_modes.pdf
tectonic report/report.tex           # compiles report/report.pdf
```

If compiling with `pdflatex` or `xelatex` instead of `tectonic`, run from inside `report/` so relative figure paths resolve:

```bash
cd report && pdflatex report.tex && pdflatex report.tex
```

To run the December 2 presentation model verification script (Node.js):

```bash
node monte-carlo-simulations/verify-model.mjs
```

## Headline Verified Metrics (`N = 512`, Equal Evaluation Budget)

| Setting | Method | VRF vs. Plain MC | Work-Normalized Efficiency (WNE) |
| :--- | :--- | :---: | :---: |
| Single-Date (`M=1`) | Antithetic Variates (AV) | `1.84x` | `2.97x` |
| Single-Date (`M=1`) | Pilot-Split CV | `4.75x` | `4.44x` |
| Single-Date (`M=1`) | Deep Pair-Regressed `AV -> CV` (Pilot) | `14.58x` | `20.79x` |
| 20-Date CVA (`M=20`) | Pilot-Split CV | `9.24x` | `8.64x` |
| 20-Date CVA (`M=20`) | Deep Pair-Regressed `AV -> CV` (Pilot) | `37.68x` | `55.94x` |
| Deep OTM (`K=150`) | Importance Sampling (Mean-Shifted) | `83.58x` | `67.11x` |
| Deep OTM (`K=160`) | Importance Sampling (Mean-Shifted) | `165.27x` | `131.89x` |
