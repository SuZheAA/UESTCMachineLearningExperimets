# UESTC Machine Learning Experiments

Two coursework experiments from the University of Electronic Science and Technology of China. Each experiment has its own source code, figures, dataset instructions, and commands for reproducing the results with Python 3.11.

## Experiments

| Directory | What it covers | Measured results |
| --- | --- | --- |
| [01 · Classical Machine Learning](01-classical-ml/README.md) | NumPy and scikit-learn perceptrons for binary MNIST classification. ID3, C4.5, and CART for a loan approval dataset. | **81.72%** and **82.25%** MNIST test accuracy. All three decision trees fit **15 of 15** loan examples. |
| [02 · Neural Networks](02-neural-networks/README.md) | A NumPy multilayer perceptron for ten-class MNIST, and PyTorch CNNs for CelebA smile detection and Fashion-MNIST. | **94.80%** MNIST test accuracy, **89.90%** for the 32-epoch CelebA baseline, and **80.95%** on Fashion-MNIST. |

Experiment 01 groups MNIST digits into 0–4 and 5–9. Experiment 02 predicts the digit itself, using a separate split. The accuracy values refer to their respective tasks and test sets.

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
```

To reproduce a run, open the README for that experiment and run its commands from the listed directory. The dataset inputs and generated outputs go inside the corresponding experiment directory.
