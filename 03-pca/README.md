# Principal Component Analysis (PCA) Study

[Read the illustrated report (PDF, 16 pages, in Chinese)](report.pdf) · [All experiments](../README.md)

Keeping more principal components makes handwritten digits look sharper, but does it also help a classifier recognize them? On the MNIST test set, going from 87 to 154 components cut the mean squared reconstruction error by **49.7%**. The classifier changed 476 predictions: 179 went from wrong to right, 182 went from right to wrong, and the other 115 stayed wrong. The net result was just 3 fewer correct answers.

![The same test samples shown as originals and as reconstructions from 10, 87, and 154 components](figures/digits.png)

## Dimensionality and task performance

PCA is fitted on 60,000 training images and evaluated on 10,000 test images. Each image has 784 pixels. Pixel values are divided by 255, then the training set mean is subtracted. Every row uses the same multi-output ridge regression classifier, and the 784-dimensional control uses the raw pixel features directly.

| Components kept | Cumulative explained variance (training) | Pixel mean squared error (test) | Classification accuracy (test) |
| ---: | ---: | ---: | ---: |
| 2 | 16.80% | 0.055669 | 32.48% |
| 10 | 48.81% | 0.034074 | 71.75% |
| 40 | 78.61% | 0.014033 | 84.61% |
| 87 | 90.01% | 0.006560 | 86.13% |
| 154 | 95.02% | 0.003302 | 86.10% |
| 331 | 99.00% | 0.000661 | 86.00% |
| 784 | 100.00% | 0.000000 | 86.04% |

Different tasks also call for different numbers of dimensions. After adding Gaussian noise with a standard deviation of 0.25, comparing the training eigenvalues with the noise variance selects 90 directions, which lowers the reconstruction error from 0.06253 to 0.01350. With only 9 dimensions, regularized LDA, which uses the labels, reaches 86.04% classification accuracy, compared with 70.30% for PCA.

## Reproduce the experiments

Use Python 3.11. Place `mnist_train.csv` and `mnist_test.csv` from Experiment 01 in [01-classical-ml](../01-classical-ml/). The original CSV files have no header, and each row holds a label from 0 to 9 followed by 784 pixel values. Keep the original row order, because the examples in the figures are the first ten test images.

Run the following commands from the repository root.

```sh
cd 03-pca
python -m pip install -r requirements.txt
python baseline.py
python experiments.py --figures output
```

- [baseline.py](baseline.py) recomputes Table 1 of the report, the variance thresholds, and the per-sample prediction changes.
- [experiments.py](experiments.py) adds projections, confusion matrices, denoising, and the LDA comparison. Without `--figures output`, it only prints the results.
- Both scripts accept `--data` to set the directory containing the CSV files. When generating figures, use `--font` to specify a Chinese font file, for example `python experiments.py --data ../01-classical-ml --figures output --font /path/to/font.ttc`. Different fonts may affect the layout.

## Figure index

The text in the figures is in Chinese.

| Topic | Figures from the report |
| --- | --- |
| Mathematical principles | [1 Projection and residual](figures/geo.png) · [2 Matrix decomposition](figures/svd.png) · [3 Explained variance ratio](figures/scree.png) |
| Algorithm and reconstruction | [4 Training workflow](figures/flow.png) · [5 Reconstruction and classification](figures/paths.png) · [6 Digit reconstruction](figures/digits.png) |
| Class differences | [7 Changes along the principal axes](figures/axes.png) · [8 Two-dimensional projection](figures/scatter.png) · [9 Confusion matrix and recall](figures/conf.png) |
| Method comparison | [10 Image denoising](figures/noise.png) · [11 PCA and LDA](figures/lda.png) · [12 Autoencoder diagram](figures/ae.png) |
