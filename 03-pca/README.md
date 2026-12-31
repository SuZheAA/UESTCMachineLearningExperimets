# 主成分分析（PCA）方法研究报告

[阅读图文报告（PDF，16 页）](report.pdf) · [返回课程目录](../README.md)

保留更多主成分，手写数字会更清晰，分类器也会认得更准吗？在 MNIST 测试集上，从 87 维增加到 154 维后，重构均方误差下降了 **49.7%**。分类器改变了 476 个预测，其中 179 个由错转对，182 个由对转错，另外 115 个仍然错误。最终只少答对了 3 张。

![同一组测试样本的原图与 10、87、154 维重构](figures/digits.png)

## 维数与任务表现

用 60,000 张训练图像拟合 PCA，在 10,000 张测试图像上评估。每张图像有 784 个像素，像素值除以 255 后减去训练集均值。所有维数都使用同一套多输出岭回归分类器，784 维对照组直接使用原始像素特征。

| 保留维数 | 训练累计方差贡献率 | 测试像素均方误差 | 测试分类准确率 |
| ---: | ---: | ---: | ---: |
| 2 | 16.80% | 0.055669 | 32.48% |
| 10 | 48.81% | 0.034074 | 71.75% |
| 40 | 78.61% | 0.014033 | 84.61% |
| 87 | 90.01% | 0.006560 | 86.13% |
| 154 | 95.02% | 0.003302 | 86.10% |
| 331 | 99.00% | 0.000661 | 86.00% |
| 784 | 100.00% | 0.000000 | 86.04% |

不同任务对维数的要求也不同。加入标准差为 0.25 的高斯噪声后，按训练特征值与噪声方差选出 90 个方向，重构误差从 0.06253 降到 0.01350。若只保留 9 维，利用标签的正则化 LDA 达到 86.04% 的分类准确率，同维 PCA 为 70.30%。

## 复现实验

使用 Python 3.11。将实验一的 `mnist_train.csv` 和 `mnist_test.csv` 放在 [01-classical-ml](../01-classical-ml/) 下。原始 CSV 无表头，每行依次为一个 0–9 标签和 784 个像素值。请保留原始行序，图中的示例取自测试集前十张。

在仓库根目录运行以下命令。

```sh
cd 03-pca
python -m pip install -r requirements.txt
python baseline.py
python experiments.py --figures output
```

- [baseline.py](baseline.py) 复算表 1、方差阈值和逐样本预测变化。
- [experiments.py](experiments.py) 增加投影、混淆矩阵、去噪和 LDA 对比。省略 `--figures output` 时只打印结果。
- 两个脚本都支持 `--data` 指定 CSV 所在目录。绘图时可用 `--font` 指定中文字体文件，如 `python experiments.py --data ../01-classical-ml --figures output --font /path/to/font.ttc`。不同字体可能影响排版。

## 插图索引

| 主题 | 报告原图 |
| --- | --- |
| 数学原理 | [1 投影与残差](figures/geo.png) · [2 矩阵分解](figures/svd.png) · [3 方差贡献率](figures/scree.png) |
| 算法与重构 | [4 训练流程](figures/flow.png) · [5 重构与分类](figures/paths.png) · [6 数字重构](figures/digits.png) |
| 类别差异 | [7 主轴变化](figures/axes.png) · [8 二维投影](figures/scatter.png) · [9 混淆矩阵与召回率](figures/conf.png) |
| 方法比较 | [10 图像去噪](figures/noise.png) · [11 PCA 与 LDA](figures/lda.png) · [12 自编码器示意图](figures/ae.png) |
