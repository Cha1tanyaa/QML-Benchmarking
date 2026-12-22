# QML Benchmarking

A benchmark of quantum and classical machine learning models on synthetic and real-world data.

It extends [XanaduAI/qml-benchmarks](https://github.com/XanaduAI/qml-benchmarks), the code behind [*Better than classical? The subtle art of benchmarking quantum machine learning models*](https://arxiv.org/abs/2403.07059) by Bowles, Ahmed and Schuld. I built the extension for my student research thesis at DHBW Stuttgart (June 2025). Circuits are simulated with [PennyLane](https://pennylane.ai/), trained with [JAX](https://jax.readthedocs.io/) and evaluated through the [scikit-learn](https://scikit-learn.org/) API.

## What I added

- **Models:** a feedforward network, a linear SVM, XGBoost, an LSTM and a QLSTM, all with the scikit-learn interface
- **Datasets:** next-day AAPL closing prices (regression) and credit card fraud (classification)
- **Pipeline:** dataset generation, a grid search in three phases, and scoring over five seeds

The other models, the synthetic data generators and the results in `results/paper/` are Xanadu's work.

## Results

### Phase 1: classical models on synthetic data

Mean test accuracy over five seeds. The best value in each row is bold.

| Dataset | Feedforward | Linear SVM | XGBoost |
|---|---|---|---|
| Bars and stripes, 8 × 8 | **1.000** | 0.596 | **1.000** |
| Bars and stripes, 32 × 32 | **1.000** | 0.532 | **1.000** |
| Linearly separable, 2 features | **1.000** | **1.000** | 0.967 |
| Linearly separable, 5 features | 0.967 | **1.000** | 0.827 |
| Linearly separable, 10 features | **0.987** | 0.913 | 0.940 |
| Linearly separable, 20 features | **0.947** | 0.940 | 0.793 |
| Hidden manifold, 2 features | **0.780** | 0.773 | 0.747 |
| Hidden manifold, 5 features | 0.640 | 0.640 | **0.793** |
| Hidden manifold, 10 features | **0.820** | **0.820** | 0.740 |
| Hidden manifold, 20 features | **0.733** | 0.700 | 0.620 |
| Hyperplanes parity, 2 hyperplanes | **0.987** | 0.967 | 0.967 |
| Hyperplanes parity, 5 hyperplanes | **0.840** | 0.733 | 0.787 |
| Hyperplanes parity, 10 hyperplanes | **0.767** | 0.733 | 0.727 |
| Hyperplanes parity, 20 hyperplanes | **0.713** | 0.640 | 0.707 |
| Two curves, 2 features | **0.773** | 0.593 | 0.700 |
| Two curves, 5 features | **0.953** | 0.547 | 0.827 |
| Two curves, 10 features | **1.000** | 0.907 | 0.853 |
| Two curves, 20 features | **1.000** | **1.000** | 0.967 |

The feedforward network is the strongest of the three overall. The linear SVM fails where the classes need a non-linear boundary, such as bars and stripes. Most test sets hold only 30 samples, so one sample is worth 3.3 percentage points and small gaps mean little.

### Phase 2: LSTM and QLSTM on stock prices

| Model | Hidden size | Train R² | Test R² | Test MSE |
|---|---|---|---|---|
| LSTM | 50 | 0.998 | −2.09 ± 0.41 | 1051 ± 139 |
| QLSTM | 20 | 0.997 | −0.91 ± 0.23 | 651 ± 80 |

### Phase 3: quantum models on credit card fraud

Accuracy is misleading here. The test set has 1,140 transactions and 2 frauds, so a model that never predicts fraud scores 99.8%. Several models do exactly that. ROC AUC is more useful but rests on the same 2 positives, so I don't rank the models on it. The values are in `results/extension/phase3/`.

## Corrections since the thesis

I revisited the project in December 2026 and corrected an error that affects the thesis.

- **XGBoost accuracy was wrong.** `predict` returned the labels 0 and 1 on datasets labelled −1 and 1, so every correct prediction of the negative class counted as an error. I fixed this and reran the search and the scoring. For example, accuracy on 10-dimensional linearly separable data is 0.940, not 0.267.

## Limitations

- The LSTM and QLSTM receive one day at a time (sequence length 1), so they cannot use earlier days beyond the moving averages and RSI in the features.
- There is no persistence baseline ("tomorrow's price is today's") for the stock data yet.
- Scaling, PCA and feature selection were fitted before the train/test split on the real-world datasets, which leaks some test information.
- Everything runs on noiseless simulators.

## Installation

Python 3.11 is recommended.

```bash
pip install -r requirements.txt
pip install -e .
```

## Usage

```bash
# 1. Generate the datasets
python tools/data_generation/generate_extension_datasets.py

# 2. Search the hyperparameters
python tools/benchmarking/orchestrate_search.py

# 3. Score the best hyperparameters over five seeds
python tools/benchmarking/run_classification.py
python tools/benchmarking/run_regression.py
```

Step 1 downloads the stock prices from Yahoo Finance. The fraud data has to be downloaded from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and saved as `data/raw/extension_sources/creditcard.csv`.

A single model can be trained directly:

```python
import numpy as np
from qml_benchmarks.data import generate_linearly_separable
from qml_benchmarks.models import DataReuploadingClassifier

np.random.seed(42)
X, y = generate_linearly_separable(n_samples=150, n_features=2, margin=0.04)

model = DataReuploadingClassifier(n_layers=2, max_vmap=32).fit(X[:120], y[:120])
print(model.score(X[120:], y[120:]))
```

Run the tests with `pytest tests`.

## Structure

| Path | Contents |
|---|---|
| `src/qml_benchmarks/` | Models, data generators and shared utilities |
| `tools/` | Scripts for data generation, search and scoring |
| `results/extension/` | Results of this project, by phase |
| `results/paper/` | Results of the original study |
| `paper/` | Xanadu's scripts for the original datasets and plots |
| `docs/` | Notes on architecture, datasets and workflow |

## Licence

Apache 2.0, see [LICENSE](LICENSE) and [NOTICE.txt](NOTICE.txt).
