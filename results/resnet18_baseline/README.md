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
- `training.csv`: training and validation metrics
- `figures/learning_curves.png`: loss and accuracy curves

## Checkpoints

Model checkpoints are stored separately on Google Drive and are not
included in this Git repository.