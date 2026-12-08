# UESTC Machine Learning Experiments

A growing collection of machine learning implementations, benchmarks, and visual demos from coursework at the University of Electronic Science and Technology of China.

## Experiment 01 · Classical Machine Learning

Can a single linear classifier tell whether a handwritten digit is below 5? On **10,000 held-out MNIST images**, the NumPy perceptron reached **81.72%** accuracy and the scikit-learn baseline reached **82.25%**.

![Ten MNIST test examples and a test accuracy comparison of the NumPy and scikit-learn perceptrons](experiments/01-classical-ml/assets/mnist-benchmark.png)

ID3, C4.5, and CART learned the same two-step rule from the loan examples. The tree first checks home ownership, then employment for applicants who do not own a home.

![Learned loan decision tree with home ownership and employment as the two decision nodes](experiments/01-classical-ml/assets/loan-decision-tree.png)

[Explore Experiment 01](experiments/01-classical-ml/) · [Perceptron code](perceptron_test.py) · [Decision tree code](DT_test/DecisionTree_entropy.py)

## Experiment 02 · Neural Networks

A NumPy multilayer perceptron reached **94.80%** test accuracy on ten-class MNIST. A PyTorch convolutional network reached **89.90%** on the 19,962-image CelebA smile classification test split after 32 epochs.

![Training and validation loss and accuracy for the CelebA baseline](experiments/02-neural-networks/assets/celeba-history.png)

[Explore Experiment 02](experiments/02-neural-networks/) · [NumPy MLP](experiments/02-neural-networks/neuralnet.py) · [PyTorch CNN](experiments/02-neural-networks/CNN.py)
