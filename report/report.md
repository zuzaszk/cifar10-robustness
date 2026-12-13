# CIFAR-10 Classification and Corruption Robustness

## Abstract

This project investigates image classification using a ResNet-18 model
trained from scratch on CIFAR-10, without pretrained weights or transfer
learning.

The main objective was to achieve at least 95% classification accuracy
on the official CIFAR-10 test set. The checkpoint selected using validation
accuracy achieved **95.26% test accuracy**, meeting this requirement.

An additional experiment evaluated robustness to three selected
CIFAR-10-C corruption types: Gaussian noise, defocus blur, and brightness.
Each corruption was evaluated at five severity levels.

The results show that high accuracy on clean images does not automatically
imply robustness to corrupted inputs. Gaussian noise caused the largest
performance degradation among the evaluated corruption types.

## 1. Project Objectives

The project had two objectives:

1. Train a convolutional neural network from random initialization and
   achieve at least 95% accuracy on the CIFAR-10 test set.
2. Investigate how image corruptions affect the classification accuracy
   of the trained model.

ResNet-18 was selected as the classification architecture.
The additional experiment focused on corruption robustness using
selected corruption types from CIFAR-10-C.

## 2. Datasets

### 2.1. CIFAR-10

CIFAR-10 contains RGB images of size 32 × 32 pixels belonging to ten
classes [1]:

- airplane;
- automobile;
- bird;
- cat;
- deer;
- dog;
- frog;
- horse;
- ship;
- truck.

The official dataset contains 50,000 training images and 10,000 test images.

A validation subset was created from the official training set:

| Subset | Images | Purpose |
|---|---:|---|
| Training | 45,000 | Model parameter updates |
| Validation | 5,000 | Checkpoint selection |
| Test | 10,000 | Final evaluation |

The validation subset contained 500 images per class.
Training and validation indices were disjoint.

The official test set was not used for checkpoint selection.

### 2.2. CIFAR-10-C

CIFAR-10-C provides corrupted versions of CIFAR-10 test images
for evaluating classification robustness [3, 4].

Three corruption types were selected:

| Dataset identifier | Description |
|---|---|
| `gaussian_noise` | Gaussian noise |
| `defocus_blur` | Defocus blur |
| `brightness` | Brightness changes |

Each corruption was evaluated at five severity levels, from 1 to 5.
Each corruption–severity combination contained 10,000 images.

This resulted in 15 model evaluations. These evaluations used corrupted
versions of the same source test images, not 150,000 independent
source images.

The experiment covered three selected corruption types rather than
the complete CIFAR-10-C benchmark.

## 3. Model Architecture

The project used ResNet-18, a convolutional neural network with residual
connections [2].

The model was created using `torchvision` with `weights=None`.
No pretrained parameters were loaded.

To adapt the architecture to CIFAR-10 images:

- the first convolution was replaced with a 3 × 3 convolution,
  using stride 1 and padding 1;
- the initial max-pooling layer was replaced with an identity operation;
- the final fully connected layer was configured to produce ten outputs.

The model returned ten logits for each image.
No separate softmax layer was added before the loss function because
`CrossEntropyLoss` expects logits.

## 4. Training Procedure

### 4.1. Image Preprocessing

Training images were processed using:

1. random cropping to 32 × 32 pixels with padding 4;
2. random horizontal flipping;
3. conversion to a tensor;
4. RGB channel normalization.

The normalization constants were:

- mean: `(0.4914, 0.4822, 0.4465)`;
- standard deviation: `(0.2023, 0.1994, 0.2010)`.

Validation, clean-test, and corruption evaluation used tensor conversion
and the same normalization, without random augmentation.

### 4.2. Training Configuration

| Parameter | Value |
|---|---|
| Optimizer | SGD |
| Initial learning rate | 0.1 |
| Momentum | 0.9 |
| Weight decay | 0.0005 |
| Batch size | 128 |
| Learning-rate schedule | Cosine annealing |
| Loss function | Cross-entropy |
| Seed | 42 |

Training was performed on a GPU in Google Colab.

Checkpoints, configurations, and metrics were stored on Google Drive.
The experiment configuration and basic environment information were
saved in `config.yaml` and `environment.json`.

The per-epoch training history is available in
[`training.csv`](../results/resnet18_baseline/training.csv).

### 4.3. Checkpoint Selection

The model was evaluated on the validation subset after each epoch.

Two checkpoints were maintained:

- `best.pt`: the checkpoint with the highest validation accuracy;
- `last.pt`: the state from the latest completed epoch.

The checkpoint selected for final evaluation came from **epoch 190**.

The selected checkpoint epoch is not necessarily the total number
of completed training epochs.

The checkpoint was selected using validation accuracy only.

## 5. Classification Results

### 5.1. Evaluation Protocol

The selected checkpoint was evaluated on the official CIFAR-10 test set.

During evaluation:

- the model ran in evaluation mode;
- gradient computation was disabled;
- model weights were not updated;
- no random image augmentation was applied.

Accuracy was calculated as the number of correct predictions divided
by the number of evaluated images.

### 5.2. Final Results

| Metric | Value |
|---|---:|
| Selected checkpoint epoch | 190 |
| Validation accuracy at selection | 95.62% |
| CIFAR-10 test accuracy | **95.26%** |
| Test cross-entropy loss | 0.1839 |
| Correct test predictions | 9,526 / 10,000 |

The model met the required minimum of 95% test accuracy.

The difference between validation and test accuracy was
0.36 percentage points.

The saved test metrics are available in
[`test_results.json`](../results/resnet18_baseline/test_results.json).

### 5.3. Learning Curves

![Training and validation learning curves](../results/resnet18_baseline/figures/learning_curves.png)

Training accuracy was measured on randomly augmented images while
model parameters were being updated.

Validation accuracy was measured in evaluation mode without random
augmentation. The two curves therefore represent different evaluation
conditions and should not be interpreted as directly equivalent.

## 6. Corruption Robustness Evaluation

### 6.1. Experimental Protocol

The same `best.pt` checkpoint used for clean-test evaluation was evaluated
on CIFAR-10-C.

No retraining, weight modification, or corruption-specific parameter
tuning was performed.

For each corruption type and severity level, the following were recorded:

- classification accuracy;
- accuracy drop relative to the clean-test result.

The accuracy drop in percentage points was calculated as:

**drop_pp = 100 × (clean_accuracy − corrupted_accuracy)**

Accuracy values in this formula are fractions between 0 and 1.
The clean-test reference was **0.9526**, corresponding to **95.26%**.

### 6.2. Results

All accuracy values in the following table are percentages.

| Severity | Gaussian noise | Defocus blur | Brightness |
|---|---:|---:|---:|
| 1 | 79.10 | 95.08 | 95.18 |
| 2 | 58.80 | 93.65 | 94.67 |
| 3 | 39.19 | 88.88 | 94.12 |
| 4 | 31.63 | 79.24 | 93.27 |
| 5 | 26.60 | 54.56 | 90.84 |

At severity 5, the accuracy drops were:

| Corruption | Accuracy | Drop from clean accuracy |
|---|---:|---:|
| Gaussian noise | 26.60% | 68.66 percentage points |
| Defocus blur | 54.56% | 40.70 percentage points |
| Brightness | 90.84% | 4.42 percentage points |

Accuracy decreased monotonically with severity for all three evaluated
corruption types.

The complete results are available in
[`corruption_results.csv`](../results/resnet18_baseline/corruption_results.csv).

![Accuracy across corruption severity levels](../results/resnet18_baseline/figures/corruption_accuracy.png)

### 6.3. Discussion

#### Gaussian Noise

Gaussian noise produced the largest performance degradation among
the evaluated corruption types.

Even severity 1 reduced accuracy to 79.10%, a drop of 16.16 percentage
points relative to the clean-test result.

At severity 5, accuracy fell to 26.60%.

#### Defocus Blur

At severity 1, accuracy remained close to the clean baseline at 95.08%.

Performance deteriorated as severity increased, reaching 54.56%
at severity 5.

#### Brightness

Brightness changes had the smallest effect among the evaluated
corruption types.

Accuracy remained above 90% at all five severity levels.
At severity 5, the drop was 4.42 percentage points.

#### Overall Interpretation

High clean-test accuracy did not guarantee comparable performance
under image corruption.

Robustness depended strongly on both corruption type and severity.

Severity levels are ordered within each corruption type. The same
severity number does not necessarily represent equivalent difficulty
across different corruption types.

## 7. Limitations

- Final results describe one selected model checkpoint.
  Variability across multiple training seeds was not evaluated.
- Only three CIFAR-10-C corruption types were assessed.
  This was not a complete benchmark evaluation.
- Methods for improving robustness, such as training on corrupted images,
  were not compared.
- Corruption evaluations used transformed versions of the same source
  test images and should not be treated as independent datasets.
- Exact numerical reproducibility across different hardware and library
  versions is not guaranteed.

The conclusions apply to this model checkpoint and the evaluated
corruption types. They should not be generalized to all convolutional
neural networks without further experiments.

## 8. Project Organization and Reproducibility

The implementation separates data processing, model construction,
training, checkpoint saving, and evaluation into Python modules.

The Google Colab notebook acts as an execution interface for these scripts.

The repository includes:

- source code;
- experiment configuration;
- the Colab notebook;
- training and validation metrics;
- clean-test results;
- corruption evaluation results;
- figures and documentation.

Datasets and model checkpoints are stored outside the Git repository.

See:

- [Colab notebook](../notebooks/colab_train.ipynb);
- [experiment results and file descriptions](../results/resnet18_baseline/README.md).

## 9. Conclusions

A ResNet-18 model was trained from scratch without pretrained weights
and achieved **95.26% accuracy on the CIFAR-10 test set**.
The main project requirement was therefore satisfied.

The robustness experiment showed substantial differences between
corruption types. Gaussian noise caused the largest accuracy degradation,
while brightness changes had the smallest impact in the evaluated range.

These findings demonstrate that clean-test accuracy alone does not
fully characterize a model's behavior under image corruption.

Future work could include the complete CIFAR-10-C benchmark, repeated
training with multiple seeds, and comparisons of robustness-enhancing
training methods.

## References

1. Krizhevsky, A. (2009).
   *Learning Multiple Layers of Features from Tiny Images.*
   [CIFAR-10 dataset page](https://www.cs.toronto.edu/~kriz/cifar.html).

2. He, K., Zhang, X., Ren, S., and Sun, J. (2016).
   *Deep Residual Learning for Image Recognition.*
   Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition.
   [Paper](https://arxiv.org/abs/1512.03385).

3. Hendrycks, D., and Dietterich, T. (2019).
   *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations.*
   International Conference on Learning Representations.
   [Paper](https://arxiv.org/abs/1903.12261).

4. *CIFAR-10-C dataset.*
   [Zenodo](https://zenodo.org/records/2535967).

5. *Robustness benchmark reference repository.*
   [GitHub](https://github.com/hendrycks/robustness).