# RASP — Residual-Aware Spectral Prediction

RASP uses the initial target residual and its Jacobian to select a pre-trained model before fine-tuning.

## Reproduce Figure 8

This Sine–Gordon example uses the included scores and test results to compare RASP with selection by initial loss and coefficient proximity. It runs on a CPU without retraining.

```bash
git clone https://github.com/changzhipeng1-prog/RASP.git
cd RASP
python -m pip install -r requirements.txt
python plots/fig08.py
```

Open `outputs/sg_test_selection.pdf` to view the figure. The selection accuracies and mean test errors are in `outputs/sg_test_sizes_200.csv`.
