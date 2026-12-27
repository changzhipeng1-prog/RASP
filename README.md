# RASP — Residual-Aware Spectral Prediction

Select a pre-trained neural network before fine-tuning on a new problem. RASP uses the initial target residual and its Jacobian. No target optimization or test labels are required to rank candidates. Actual fine-tuning trajectories are used to evaluate the ranking.

## Reproduce the paper from saved observations

Run from this directory with Python 3.10 or later. No GPU, external datasets, model downloads, LaTeX or cluster account are required for this route.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -p test_rasp.py
python -m unittest discover -s tests -p test_pipeline.py
python reproduce.py
```

The default command validates the hashes of 22 input files, recomputes selection metrics, and writes 13 PDF and PNG pairs and numerical CSV files to `outputs/`. Use `python reproduce.py tables` or `python reproduce.py figures` to run either stage separately. The figures use the supplied observations and diagnostics. The tables command generates numerical results, not LaTeX formatting. Tables of architectures, source tasks and normalization are specifications in the manuscript.

| Paper | Computation | Inputs under data/ |
|---|---|---|
| Fig. 1 | plots/fig01.py | pools.json, function_fitting.json |
| Fig. 2 | plots/fig02.py | constructed.json, diagnostics/natural_counterexamples.json, random_gd_control.json |
| Fig. 3 | plots/fig03.py | fixed/ |
| Fig. 4 | plots/fig04.py | width.csv |
| Fig. 5 | plots/fig05.py | diagnostics/ |
| Fig. 6 | plots/fig06.py | sg_pairs.json, settings.csv, diagnostics/recompute.json |
| Fig. 7 and Fig. SM2 | plots/fig07_sm2.py | sg_subset_sweep.csv, sg_xavier_control.json, pools.json |
| Fig. 8 | plots/fig08.py | sine_gordon.json, sg_scores.csv, sg_selection.csv |
| Figs. 9 and 10 | plots/fig09.py, plots/fig10.py | operators.csv |
| Fig. SM1 | plots/sm1.py | diagnostics/ and recorded Jacobian snapshots |
| Fig. SM3 | plots/sm3.py | operators.csv, heat Adam control |
| Tables 2, SM2–SM7 | tables.py | pools.json, settings.csv |
| Tables 4, SM8–SM9 | plots/results.py | operators.csv |

### What to check

* `outputs/selection.csv` covers 60 settings per optimizer. Each setting fixes the target, candidate pool, subset size and number of updates. Average RASP training selection accuracy is 89.7% for GD and 83.9% for Adam. All 348 GD source models are retained, including the 51 that reached the update limit.
* `outputs/timing.csv` reports mean wall time per candidate in milliseconds and preparation time as a percentage of 200 Adam updates. These are recorded timings, not a benchmark on your machine.
* `outputs/stats.csv` contains DeepONet accuracy and error by equation, optimizer, update count, subset size and rule. RASP test selection accuracy averages 96.6% for GD and 63.4% for Adam. The codes E and H denote elliptic and heat problems. The three test sets use unseen functions.
* `outputs/elliptic_gd_selection.csv` and `outputs/sg_test_sizes_200.csv` summarize test performance at 200 updates as the candidate count increases from 2 to 12.

The recorded selection data use `spectrum` or `score` for RASP, `intuition` or `prior` for the source rule, and `s0` for initial MSE. Accuracy and relative errors in selection.csv and stats.csv are fractions. MSE is an unscaled mean of squared residuals. Columns marked pct or percent are already in percent. Multiply the unscaled means by 100 for the supplementary MSE columns labeled with a percent sign.

## Use the selector

```python
from rasp import spectrum, log_score, select

# Each pair contains the initial residual vector and its Jacobian.
candidates = [([1., 0.], [[1., 0.], [0., 1.]]),
              ([2., 0.], [[3., 0.], [0., 1.]])]
scores = [log_score(*spectrum(r, J), t=0.2, n=len(r)) for r, J in candidates]
print(select(scores))  # [1], with zero-based indices
```

For each eigenpair of the initial residual kernel, the score adds the squared projection times the exponential decay factor, then divides by the number of residuals. At time zero this is the initial MSE. The logarithm preserves ordering and prevents underflow. Use `adam=True` for the initial diagonal gradient normalization and `mean=True` for half mean squared loss. The default is half summed squared loss. Retain the energy of zero modes. The numerical cutoff of 1e-12 in Fig. 3 is for counting eigenvalues only.

The evaluation enumerates subsets within each seed. It splits tied selections uniformly, counts all true minimizers as correct, and averages within each seed before averaging seeds equally. A win uses the lower mean error for a setting. Drop is the median relative error reduction over wins against the specified baseline. Test data are used only for evaluation.

## Regenerate experiments from scratch

These are **optional** research runs. They write new files to `outputs/` and never replace `data/`. The scripts consolidate the original experiment implementations into portable entry points. They do not submit cluster jobs. Use an allocated GPU for training. Install a compatible PyTorch build and run the commands below from the repository root.

```bash
python -m pip install -r requirements-training.txt
python -m unittest discover -s tests
python reproduce.py --train
```

`experiments/pipeline.py` runs 26 jobs sequentially on one CUDA device. They cover the fixed kernel, the two-dimensional width experiment, the constructed pair, 20 training pools, hard boundary conditions and two operator equations. Each job generates its own inputs. A completed file in `outputs/raw/` is reused on restart. Use an empty `--run-dir` for a clean run after changing settings. The elliptic QR needs a high-memory GPU. Its dense double-precision Jacobian alone occupies about 8 GB, before QR factors and workspace.

To rebuild tables and plots from completed jobs without training again, run

```bash
python reproduce.py --from-runs
```

Both commands write processed inputs to `outputs/regenerated/data/` and figures and tables to `outputs/regenerated/outputs/`. Missing jobs stop analysis. This path never fills gaps with archived results. Check `selection.csv`, `stats.csv` and the 13 figure pairs there. The timing file here measures the new run.

### Individual experiments

The following commands and the loop below are an alternative to `--train`. They write directly into `outputs/`. Once all have finished, run `python reproduce.py --from-runs --run-dir outputs`.

```bash
python -m experiments.width fixed
python -m experiments.width trained
python -m experiments.reversal
python -m experiments.pools sine_gordon hard GD
python -m experiments.operators elliptic
python -m experiments.operators heat
```

To run all function fitting and PDE selection pools, use the following loop. Each invocation trains every candidate and evaluates the target for 200 updates. The width pools cover only fitting and Sine–Gordon. There are no DeepONet width pools.

```bash
set -e
for opt in GD Adam; do
  for task in function_fitting sine_gordon cubic_helmholtz bratu; do
    for pool in source_coefficient source_function; do
      python -m experiments.pools "$task" "$pool" "$opt"
    done
  done
  for task in function_fitting sine_gordon; do
    python -m experiments.pools "$task" network_width "$opt"
  done
done
```

* **Fitting and PDEs.** Use 256 uniform points and two tanh hidden layers. The GD pools use source Adam at 0.002 until source MSE reaches 1e-4 or 30,000 updates. The Adam pools use 10,000 source updates. For PDE coefficient pools the forcing is fixed. Coefficient and function experiments use seeds 0–2. Width uses seeds 0–4. Target GD uses the reciprocal of the largest initial kernel eigenvalue across the pool. Adam starts with fresh state at 0.001. The hard boundary experiment uses 254 interior residuals and a 2,049-point test grid.
* **Width.** The fixed ReLU model uses an exact discrete GD calculation with 1,024 points. The two-dimensional tanh model uses all-parameter GD at 0.3, training on a 32 by 32 midpoint grid and testing on a disjoint 128 by 128 grid at 100, 200, 1,000 and 5,000 updates.
* **DeepONet.** Both problems use 12 coefficients, seeds 0–2, 1,024 input functions, 32 sensors and hidden width 64. The elliptic experiment uses 64 queries per input, 10,000 source updates and thin QR. Heat uses 32 locations at four times, 30,000 source updates and Lanczos quadrature. The training seed is 62401 and test seeds are 62410–62412. Both use half mean squared loss. The elliptic QR requires substantial GPU memory. The reference implementation processes candidates sequentially.

### Reproducibility limits

The saved-data workflow checks GD scores at 0, 50 and 200 updates against the recorded spectra and compares all 120 fitting/PDE settings with the reference CSV. For Adam and the operator experiments it starts from stored candidate scores. Some panels use aggregated observations, including coincident scatter points. The repository omits weights and training logs. The raw-to-figure interface was tested with archived candidate observations and the fixed-kernel calculation. The full CUDA training campaign has not been rerun for this release. New trajectories and times can vary with hardware, library versions and numerical precision.

Plot rendering can vary slightly with fonts and Matplotlib versions. Figure 1 originally used Matplotlib 3.7.5. Most remaining panels were checked with Matplotlib 3.9.4. The original results and every plotted method are kept separate from exploratory experiments.
