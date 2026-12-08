# Experiment 01 · Classical Machine Learning

[All experiments](../README.md)

Train a single-layer perceptron to divide MNIST digits into 0–4 and 5–9, then compare three tree-building algorithms on a small loan approval dataset.

## Perceptron on MNIST

Each 28 × 28 image is flattened to 784 features and scaled to the range 0–1. The models predict whether the digit belongs to 0–4 or 5–9. Both use the same 60,000 training images and 10,000 test images, with 30 passes over the training data.

| Model | Correct test predictions | Test accuracy |
| --- | ---: | ---: |
| NumPy perceptron | 8,172 / 10,000 | **81.72%** |
| scikit-learn perceptron | 8,225 / 10,000 | **82.25%** |

The NumPy model visits samples in file order. The scikit-learn baseline shuffles each epoch with a fixed seed of 42 and classified 53 more test examples correctly in this run.

![Ten MNIST predictions and a test accuracy comparison for the two perceptrons](assets/mnist-benchmark.png)

[NumPy implementation](perceptron_test.py) · [scikit-learn baseline](perceptron_sklearn.py)

## Decision trees for loan approval

ID3 selects splits by information gain. C4.5 compares gain ratios after filtering on information gain. CART evaluates binary splits using Gini impurity. The three implementations agree on the illustrated rule and classify all 15 examples used to build the trees. This measures training fit on a small teaching dataset.

![English rendering of the shared decision rule](assets/loan-decision-tree.png)

The **14 passing tests** cover split metrics, tree structure, predictions, unseen branches, and the C4.5 attribute filter.

[ID3 and C4.5](DT_test/DecisionTree_entropy.py) · [CART](DT_test/DecisionTree_CART.py) · [Tests](DT_test/test_DT.py)

## Run the experiment

Start from the repository root. The following PowerShell commands use a dedicated Python 3.11 environment for this experiment.

```powershell
Set-Location 01-classical-ml
py -3.11 -m venv .venv
$python = (Resolve-Path '.venv/Scripts/python.exe').Path
& $python -m pip install -r requirements.txt
```

### Perceptron benchmark

Place the course-provided `mnist_train.csv` and `mnist_test.csv` in `01-classical-ml/` alongside the two perceptron scripts. The CSV files have no header. Each row contains a digit label followed by the 784 pixel values.

```powershell
& $python perceptron_test.py
& $python perceptron_sklearn.py
```

### Decision trees and tests

The loan examples are included in the test script. To generate the tree PDFs, install the Graphviz executable and put `dot` on `PATH`, or place the portable Windows build at `01-classical-ml/Graphviz/bin/dot.exe`. The PDFs are written into `DT_test/`. [Graphviz downloads](https://graphviz.org/download/)

```powershell
& $python -m unittest -v DT_test.test_DT
& $python DT_test/test_DT.py --viz
```
