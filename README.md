# UESTC Machine Learning Experiments

Two coursework experiments and a study of principal component analysis (PCA) from the University of Electronic Science and Technology of China. Each directory includes code, figures, dataset instructions, and commands for Python 3.11.

## Experiments

| Directory | What it covers | Measured results |
| --- | --- | --- |
| [01 · Classical Machine Learning](01-classical-ml/README.md) | NumPy and scikit-learn perceptrons for binary MNIST classification. ID3, C4.5, and CART for a loan approval dataset. | **81.72%** and **82.25%** MNIST test accuracy. All three decision trees fit **15 of 15** loan examples. |
| [02 · Neural Networks](02-neural-networks/README.md) | A NumPy multilayer perceptron for ten-class MNIST, and PyTorch CNNs for CelebA smile detection and Fashion-MNIST. | **94.80%** MNIST test accuracy, **89.90%** for the 32-epoch CelebA baseline, and **80.95%** on Fashion-MNIST. |
| [03 · Principal Component Analysis](03-pca/README.md) | [Illustrated report in Chinese](03-pca/report.pdf) with MNIST reconstruction, classification, denoising, and a comparison with LDA. | **87 components** retain 90.01% of training variance. Increasing to 154 almost halves reconstruction error while classification accuracy changes by just 0.03 percentage points. |

Experiment 01 groups MNIST digits into 0–4 and 5–9. Experiment 02 predicts the digit itself using a separate split. The PCA study uses the original ten labels from Experiment 01's CSV files.

## Repository layout

```text
01-classical-ml/
  DT_test/           Decision tree implementations, tests, and visualization
  assets/            Perceptron benchmark and loan decision tree
  perceptron_*.py    NumPy and scikit-learn training scripts
  requirements.txt   Experiment 01 dependencies
  README.md          Results, dataset setup, and commands
02-neural-networks/
  assets/            MNIST, CelebA, and Fashion-MNIST training curves
  neuralnet.py       NumPy model and backpropagation
  test_neural_network.py  MNIST training and evaluation
  CNN.py                  CelebA and Fashion-MNIST training and evaluation
  img_processing.py       Image augmentation demo
  README.md          Results, dataset setup, and commands
03-pca/
  report.pdf         Illustrated research report in Chinese
  baseline.py        Reproduce the main results table
  experiments.py     Extended experiments and figure generation
  figures/           Twelve figures in report order in the study README
  README.md          Results and reproduction instructions
```

Follow the README in each directory to reproduce the results. The PCA scripts look for the MNIST files in `01-classical-ml/` by default.
