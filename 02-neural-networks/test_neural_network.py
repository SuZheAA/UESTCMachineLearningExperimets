import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from neuralnet import NeuralNetMLP, int_to_onehot


def minibatch_generator(X, y, minibatch_size, rng=None):
    indices = np.arange(len(y))
    if rng is not None:
        rng.shuffle(indices)
    for start in range(0, len(indices), minibatch_size):
        batch_idx = indices[start:start + minibatch_size]
        yield X[batch_idx], y[batch_idx]


def compute_mse_and_acc(nnet, X, y, num_labels=10, minibatch_size=100):
    squared_error = 0.0
    correct_predictions = 0
    for features, targets in minibatch_generator(X, y, minibatch_size):
        _, probas = nnet.forward(features)
        onehot_targets = int_to_onehot(targets, num_labels)
        squared_error += np.square(onehot_targets - probas).sum()
        correct_predictions += (probas.argmax(axis=1) == targets).sum()
    # MSE = 所有样本、所有类别的平方误差总和 / (样本数 × 类别数)。
    return squared_error / (len(y) * num_labels), correct_predictions / len(y)


def train(model, X_train, y_train, X_valid, y_valid, num_epochs,
          learning_rate=0.1, minibatch_size=100):
    epoch_loss = []
    epoch_train_acc = []
    epoch_valid_acc = []
    rng = np.random.default_rng(123)

    for epoch in range(1, num_epochs + 1):
        for features, targets in minibatch_generator(X_train, y_train, minibatch_size, rng):
            hidden, outputs = model.forward(features)
            grad_out, grad_bias_out, grad_hidden, grad_bias_hidden = model.backward(
                features, hidden, outputs, targets
            )
            # 小批量梯度下降，参数 θ ← θ − η · ∂L/∂θ。
            model.weight_h -= learning_rate * grad_hidden
            model.bias_h -= learning_rate * grad_bias_hidden
            model.weight_out -= learning_rate * grad_out
            model.bias_out -= learning_rate * grad_bias_out

        train_mse, train_acc = compute_mse_and_acc(model, X_train, y_train, model.num_classes)
        valid_mse, valid_acc = compute_mse_and_acc(model, X_valid, y_valid, model.num_classes)
        epoch_loss.append(train_mse)
        epoch_train_acc.append(train_acc)
        epoch_valid_acc.append(valid_acc)
        print(f'Epoch {epoch:03d}/{num_epochs:03d} | Train MSE {train_mse:.5f} | '
              f'Valid MSE {valid_mse:.5f} | Train acc {train_acc:.2%} | Valid acc {valid_acc:.2%}',
              flush=True)

    return epoch_loss, epoch_train_acc, epoch_valid_acc


def read_mnist(path):
    with path.open(encoding='utf-8') as source:
        for line in source:
            if line.strip().lower() == '@data':
                break
        else:
            raise ValueError(f'未找到 ARFF 数据段：{path}')
        data = pd.read_csv(source, header=None, dtype=np.float64)
    # x' = 2x / 255 − 1，将 8 位像素映射至 [-1, 1]。
    X = 2.0 * data.iloc[:, :-1].to_numpy() / 255.0 - 1.0
    y = data.iloc[:, -1].to_numpy(dtype=np.int64)
    return X, y


def stratified_split(y, size, seed=123):
    """返回其余样本和留出集的索引，留出集大小恰好为 size。"""
    rng = np.random.default_rng(seed)
    labels, counts = np.unique(y, return_counts=True)
    quotas = counts * (size / len(y))
    sample_counts = np.floor(quotas).astype(int)
    remaining = size - sample_counts.sum()
    sample_counts[np.argsort(-(quotas - sample_counts), kind='stable')[:remaining]] += 1
    kept, held_out = [], []
    for label, count in zip(labels, sample_counts):
        indices = rng.permutation(np.flatnonzero(y == label))
        held_out.append(indices[:count])
        kept.append(indices[count:])
    return rng.permutation(np.concatenate(kept)), rng.permutation(np.concatenate(held_out))


def save_or_show(fig, output_dir, filename):
    fig.tight_layout()
    if output_dir is None:
        plt.show()
    else:
        fig.savefig(output_dir / filename, dpi=180)
    plt.close(fig)


def show_digits(images, rows, output_dir, filename):
    fig, axes = plt.subplots(rows, 5, figsize=(7.5, 1.5 * rows))
    for ax, image in zip(axes.flat, images):
        ax.imshow(image.reshape(28, 28), cmap='Greys', vmin=-1, vmax=1)
        ax.set_axis_off()
    save_or_show(fig, output_dir, filename)


def main():
    parser = argparse.ArgumentParser(description='用 NumPy 训练 MNIST 前馈神经网络')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--output-dir', type=Path, help='保存图片和指标到该目录')
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('--epochs 必须大于零')
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)

    print('开始读取 MNIST 数据', flush=True)
    X, y = read_mnist(Path(__file__).with_name('52667'))
    print(f'MNIST: features={X.shape}, labels={y.shape}', flush=True)
    show_digits([X[np.flatnonzero(y == label)[0]] for label in range(10)],
                2, args.output_dir, 'mnist_digits.png')
    show_digits(X[np.flatnonzero(y == 7)[:25]], 5, args.output_dir, 'mnist_sevens.png')

    remaining, test = stratified_split(y, 10_000)
    train_subset, valid_subset = stratified_split(y[remaining], 5_000)
    training, valid = remaining[train_subset], remaining[valid_subset]
    print(f'Train/validation/test: {len(training)}/{len(valid)}/{len(test)}', flush=True)

    model = NeuralNetMLP(num_features=784, num_hidden=50, num_classes=10)
    loss, train_acc, valid_acc = train(model, X[training], y[training], X[valid], y[valid], args.epochs)
    test_mse, test_acc = compute_mse_and_acc(model, X[test], y[test])
    print(f'Test MSE: {test_mse:.6f} | Test accuracy: {test_acc:.2%}', flush=True)

    epochs = np.arange(1, args.epochs + 1)
    fig, (loss_ax, acc_ax) = plt.subplots(1, 2, figsize=(10, 3.6))
    loss_ax.plot(epochs, loss, color='#245d90')
    loss_ax.set(xlabel='Epoch', ylabel='Training MSE')
    acc_ax.plot(epochs, train_acc, label='Training', color='#245d90')
    acc_ax.plot(epochs, valid_acc, label='Validation', color='#bd650b')
    acc_ax.set(xlabel='Epoch', ylabel='Accuracy')
    acc_ax.legend()
    save_or_show(fig, args.output_dir, 'mnist_history.png')

    if args.output_dir is not None:
        pd.DataFrame({'epoch': epochs, 'train_mse': loss, 'train_acc': train_acc,
                      'valid_acc': valid_acc}).to_csv(args.output_dir / 'mnist_history.csv', index=False)
        pd.DataFrame([{'test_mse': test_mse, 'test_acc': test_acc}]).to_csv(
            args.output_dir / 'mnist_summary.csv', index=False
        )


if __name__ == '__main__':
    main()
