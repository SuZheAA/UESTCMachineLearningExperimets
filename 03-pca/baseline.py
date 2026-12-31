"""复算文献报告的图表数据。依赖 Python 3 与 NumPy。

默认读取同一项目“01-classical-ml”目录中的 mnist_train.csv 和 mnist_test.csv。
也可以用 --data 指定两个 CSV 所在的目录。首列为标签，无表头。
程序只读取数据，结果打印到终端。
"""
from pathlib import Path
import argparse
import numpy as np


def load_data(folder, split):
    values = np.loadtxt(folder / f"mnist_{split}.csv", delimiter=",", dtype=np.uint8)
    if values.shape[1] != 785:
        raise ValueError("应有一列标签和 784 列像素")
    return values[:, 1:] / 255.0, values[:, 0]


def main(folder):
    x, y = load_data(folder, "train")
    test, labels = load_data(folder, "test")
    n, d = x.shape
    mean = x.mean(axis=0)
    x -= mean
    test -= mean
    eig, directions = np.linalg.eigh(x.T @ x / (n - 1))
    eig = eig[::-1].clip(min=0)
    directions = directions[:, ::-1]
    ratios = eig / eig.sum()
    cumulative = ratios.cumsum()
    print(f"训练集 {n} 张，测试集 {len(test)} 张，总方差 {eig.sum():.6f}")
    print("图 3 前 40 个主成分的贡献率（%）", np.round(100 * ratios[:40], 4))
    for threshold in [0.90, 0.95, 0.99]:
        print(f"{threshold:.0%} 所需维数", np.searchsorted(cumulative, threshold) + 1)
    targets = np.eye(10)[y]
    prior = targets.mean(axis=0)
    targets -= prior
    preds = {}
    print("表 1  维数   累计贡献率     测试均方误差     测试准确率")
    for k in [2, 10, 40, 87, 154, 331, d]:
        # 全维对照直接在原像素空间拟合，核对正交旋转不变性。
        basis = directions[:, :k] if k < d else np.eye(d)
        z = x @ basis
        new = test @ basis
        residual = test - new @ basis.T
        mse = (residual**2).mean()
        # 目标为残差平方和加系数平方和，截距等于各类别的训练频率。
        weights = np.linalg.solve(z.T @ z + np.eye(k), z.T @ targets)
        pred = (new @ weights + prior).argmax(axis=1)
        preds[k] = pred
        print(f"{k:9d} {cumulative[k-1]:12.2%} {mse:16.6f} {(pred==labels).mean():14.2%}")
        if k == 87:
            print("87 维训练均方误差", eig[k:].sum() * (n - 1) / (n * d))
        del z, new, residual
    a, b = preds[87], preds[154]
    print("图 6 前十张标签", labels[:10])
    for k in [10, 87, 154]:
        print(f"{k} 维预测", preds[k][:10])
    print("预测改变、错转对、对转错、两次均错且预测不同",
          (a != b).sum(), ((a != labels) & (b == labels)).sum(),
          ((a == labels) & (b != labels)).sum(),
          ((a != labels) & (b != labels) & (a != b)).sum())
    for digit in [5, 8]:
        part = labels == digit
        print(f"数字 {digit} 总数、87 维和 154 维答对数",
              part.sum(), (a[part] == digit).sum(), (b[part] == digit).sum())


if __name__ == "__main__":
    default = Path(__file__).resolve().parent.parent / "01-classical-ml"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=default, help="含两个 MNIST CSV 的目录")
    main(parser.parse_args().data)
