# ResNet-18 Baseline Results

## Experiment

ResNet-18 adapted for CIFAR-10 images of size 32 × 32.
The model was trained from random initialization without pretrained weights.

## Dataset split

- Training: 45,000 images
- Validation: 5,000 images
- Test: 10,000 images

## Current results

- Best validation accuracy: 95.62%
- Best validation epoch: 190
- Completed epochs: 200
- Test accuracy: not evaluated yet

The best checkpoint was selected using validation accuracy only.

## Included files

- `config.yaml`: experiment configuration
- `environment.json`: training environment information
- `summary.json`: best validation accuracy, best checkpoint epoch, and total number of completed epochs
- `test_results.json`: final CIFAR-10 test metrics for the selected checkpoint
- `training.csv`: training and validation metrics
- `corruption_results.csv`: accuracy and accuracy drops for three CIFAR-10 test set
- `figures/learning_curves.png`: loss and accuracy curves

## Checkpoints

Model checkpoints are stored separately on Google Drive and are not
included in this Git repository.

## Results

The model was trained from random initialization without pretrained weights.
The final checkpoint was selected using validation accuracy only.

| Metric | Value |
|---|---:|
| Selected checkpoint epoch | 190 |
| Validation accuracy at selection | 95.62% |
| CIFAR-10 test accuracy | 95.26% |
| CIFAR-10 test cross-entropy loss | 0.1839 |
| Correct test predictions | 9,526 / 10,000 |

The model achieved the required minimum of 95% accuracy on the
CIFAR-10 test set.

The selected checkpoint is fixed for the subsequent robustness experiment.

## Robustness Evaluation

The same checkpoint used for clean-test evaluation was assessed on
three CIFAR-10-C corruption types at five severity levels.

| Corruption | Severity 1 accuracy | Severity 5 accuracy | Severity 5 drop |
|---|---:|---:|---:|
| Gaussian noise | 79.10% | 26.60% | 68.66 pp |
| Defocus blur | 95.08% | 54.56% | 40.70 pp |
| Brightness | 95.18% | 90.84% | 4.42 pp |

Drops are measured relative to the clean-test accuracy of 95.26%.

This is a selected-corruption evaluation, not the complete CIFAR-10-C
benchmark. No additional training was performed.
