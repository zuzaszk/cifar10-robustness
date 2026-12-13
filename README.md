# CIFAR-10 Classification and Robustness Evaluation

## Project Overview

This project trains a ResNet-18 model from scratch on CIFAR-10 and evaluates its robustness to selected image corruptions from CIFAR-10-C.

No pretrained weights or transfer learning were used.

## Main Results

| Metric | Value |
|---|---:|
| Selected checkpoint epoch | 190 |
| Validation accuracy at selection | 96.62% |
| CIFAR-10 test accuracy | 95.26% |
| CIFAR-10 test loss | 0.1839 |

The model achieved the required minimum of 95% test accuracy,

Robustness was evaluated on Gaussian noise, defocus blur, and brightness, each at five severity levels.

## Repository Structure

- `configs/`: experiment configuration
- `src/`: data pipleine, model, training utilities, and checkpoint saving
- `scripts/`: training and evaluation entry points
- `notebooks/`: Google Colab workflow
- `results/`: saved metrics, figures, and experiment descriptions
- `report/`: final project report

## Installation

Python 3.11 or 3.12 is recommended.

```
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Running the Project

Run commands from the repository root.

### Pipeline smoke test

```
python -m scripts.smoke_test --config configs/resnet18.yaml
```

### Training

```
python -m scripts.train --config configs/resnet18.yaml
```

### Clean-test evaluation

```
python -m scripts.evaluate \
 --checkpoint PATH_TO_EXPERIMENT/checkpoints/best.pt \
 --device auto
```

### Robustness evaluation

The clean-test evaluation must be completed first.

```
python -m scripts.evaluate_corruptions \
 --checkpoint PATH_TO_EXPERIMENT/checkpoints/best.pt \
 --data-dir PATH_TO_CIFAR_10_C \
 --device auto
```

Model checkpoints and datasets are stored outside the Git repository.

Replace the example paths with actual local paths!

## Google Colab

See [the Colab notebook](notebooks/colab_train.ipynb) for GPU setup, Google Drive storage, training, and evaluation.

Full training should be started manually.

Running all notebook cells may start a new training experiment.

## Automated Tests

Run the tests from the repository root:

```
python -m pytest tests -q
```

The tests verify dataset-split integrity, reproducibility, and model architecture and output shapes.

They do not require downloading CIFAR-10, loading a trained checkpoint, or retraining the model.

## Results

See [experiment results](results/resnet18_baseline/README.md) for detailed metrics and figures.

## Reports

- [English report - Markdown](report/report.md)
- [Polish report - PDF](report/pdf/report_pl.pdf)
- [Polish report - LaTeX source](report/latex/main.tex)

## Dataset Sources

- CIFAR-10: https://cave.cs.toronto.edu/kriz/cifar.html
- CIFAR-10-C: https://zenodo.org/records/2535967
- Benchmark reference: https://github.com/hendrycks/robustness

## Limitations

Robustness was evaluated on three selected corruption types, not the complete CIFAR-10-C benchmark.

Results are reported for one selected model checkpoint.

The same checkpoint was used for clean and corrupted-image evaluation.

Exact numerical reproducibility across different devices and library versions is not guaranteed.
