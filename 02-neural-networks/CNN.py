import argparse
import csv
import json
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import torchvision
from torchvision import transforms
from torch.utils.data import Subset, random_split
from torch.utils.data import DataLoader


def get_smile(attr):
    """从 40 维属性标签中取出"是否微笑"。

    CelebA 属性向量的零基下标 31 对应 Smiling。
    输入：attr —— 长度 40 的属性张量
    输出：标量张量，1 表示微笑，0 表示不微笑
    """
    return attr[31]


def build_model(dropout_position='early', num_classes=1):
    """构建 CelebA 微笑二分类的 CNN。

    输入：Dropout 位置和输出类别数。
    输出：接受 (N, 3, 64, 64) 的网络。二分类返回微笑概率，多分类返回各类别分数。
    """
    model = nn.Sequential()

    # 第1个卷积块：3x64x64 -> conv1(3->32) -> 32x64x64 -> pool1 -> 32x32x32
    model.add_module('conv1', nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1))
    model.add_module('relu1', nn.ReLU())
    model.add_module('pool1', nn.MaxPool2d(kernel_size=2))
    if dropout_position == 'early':
        model.add_module('dropout1', nn.Dropout(p=0.5))

    # 第2个卷积块：32x32x32 -> conv2(32->64) -> 64x32x32 -> pool2 -> 64x16x16
    model.add_module('conv2', nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1))
    model.add_module('relu2', nn.ReLU())
    model.add_module('pool2', nn.MaxPool2d(kernel_size=2))
    if dropout_position == 'early':
        model.add_module('dropout2', nn.Dropout(p=0.5))

    # 第3个卷积块：64x16x16 -> conv3(64->128) -> 128x16x16 -> pool3 -> 128x8x8
    model.add_module('conv3', nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1))
    model.add_module('relu3', nn.ReLU())
    model.add_module('pool3', nn.MaxPool2d(kernel_size=2))

    # 第4个卷积块：128x8x8 -> conv4(128->256) -> 256x8x8
    model.add_module('conv4', nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, padding=1))
    model.add_module('relu4', nn.ReLU())

    # 全局平均池化 + 展平：256x8x8 -> 256x1x1 -> 256
    model.add_module('pool4', nn.AvgPool2d(kernel_size=8))  # 用平均池化，演示和上面最大池化的不同
    if dropout_position == 'late':
        model.add_module('dropout4', nn.Dropout(p=0.5))
    model.add_module('flatten', nn.Flatten())

    # 输出层：256 -> 1，再用 sigmoid 压到 (0, 1) 作为概率
    model.add_module('fc', nn.Linear(256, num_classes))
    if num_classes == 1:
        model.add_module('sigmoid', nn.Sigmoid())

    return model


def get_data_loaders(image_path='./', batch_size=32, workers=0, pin_memory=False,
                     train_size=16_000, valid_size=1_000, test_size=None):
    """构建训练 / 验证 / 测试三个 DataLoader。

    输入：image_path —— 数据集根目录；batch_size —— 批大小
    输出：(train_dl, valid_dl, test_dl)
    """
    # 定义图像的变换：训练集用随机增强
    transform_train = transforms.Compose([
        transforms.RandomCrop([178, 178]),
        transforms.RandomHorizontalFlip(),
        transforms.Resize([64, 64]),
        transforms.ToTensor(),
    ])

    # 验证 / 测试集用中心裁切（确定性变换），保证每次评估结果可复现
    transform = transforms.Compose([
        transforms.CenterCrop([178, 178]),
        transforms.Resize([64, 64]),
        transforms.ToTensor(),
    ])

    # target_transform=get_smile：把 40 维多属性标签转换为"是否微笑"的二分类标签
    celeba_train_dataset = torchvision.datasets.CelebA(
        image_path, split='train', target_type='attr',
        download=False, transform=transform_train, target_transform=get_smile)
    celeba_valid_dataset = torchvision.datasets.CelebA(
        image_path, split='valid', target_type='attr',
        download=False, transform=transform, target_transform=get_smile)
    celeba_test_dataset = torchvision.datasets.CelebA(
        image_path, split='test', target_type='attr',
        download=False, transform=transform, target_transform=get_smile)

    print('Train set:', len(celeba_train_dataset))
    print('Validation set:', len(celeba_valid_dataset))
    print('Test set:', len(celeba_test_dataset))

    # 与指导书一致，取原有划分的前 16000 / 1000 张图片用于训练和验证。
    celeba_train_dataset = Subset(celeba_train_dataset, range(min(train_size, len(celeba_train_dataset))))
    celeba_valid_dataset = Subset(celeba_valid_dataset, range(min(valid_size, len(celeba_valid_dataset))))
    if test_size is not None:
        celeba_test_dataset = Subset(celeba_test_dataset, range(min(test_size, len(celeba_test_dataset))))

    print('Train set:', len(celeba_train_dataset))
    print('Validation set:', len(celeba_valid_dataset))

    return make_loaders(celeba_train_dataset, celeba_valid_dataset, celeba_test_dataset,
                        batch_size, workers, pin_memory)


def make_loaders(train_set, valid_set, test_set, batch_size, workers, pin_memory):
    loader_options = dict(batch_size=batch_size, num_workers=workers, pin_memory=pin_memory,
                          persistent_workers=workers > 0)
    train_dl = DataLoader(train_set, shuffle=True, generator=torch.Generator().manual_seed(1),
                          **loader_options)
    return train_dl, DataLoader(valid_set, **loader_options), DataLoader(test_set, **loader_options)


def get_fashion_loaders(image_path, batch_size, workers, pin_memory, train_size, valid_size):
    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
    ])
    dataset = torchvision.datasets.FashionMNIST(image_path, train=True, download=True, transform=transform)
    test_set = torchvision.datasets.FashionMNIST(image_path, train=False, download=True, transform=transform)
    train_set, valid_set, _ = random_split(
        dataset, [train_size, valid_size, len(dataset) - train_size - valid_size],
        generator=torch.Generator().manual_seed(1),
    )
    return make_loaders(train_set, valid_set, test_set, batch_size, workers, pin_memory)


def run_epoch(model, loader, device, loss_fn=None, optimizer=None):
    training = optimizer is not None
    model.train(training)
    totals = torch.zeros(2, dtype=torch.float64, device=device)
    sample_count = 0
    with torch.set_grad_enabled(training):
        for features, targets in loader:
            features = features.to(device, non_blocking=True, memory_format=torch.channels_last)
            targets = targets.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            outputs = model(features)
            if outputs.shape[1] == 1:
                scores = outputs[:, 0]
                predictions = scores > 0.5
                loss_targets = targets.to(dtype=scores.dtype)
            else:
                scores = outputs
                predictions = outputs.argmax(dim=1)
                loss_targets = targets.long()
            if loss_fn is not None:
                loss = loss_fn(scores, loss_targets)
                if training:
                    loss.backward()
                    optimizer.step()
                # 按实际批大小加权，L = Σ(批均值 × 批大小) / 样本数。
                totals[0] += loss.detach().double() * targets.size(0)
            totals[1] += (predictions == targets).sum()
            sample_count += targets.size(0)
    if sample_count == 0:
        raise ValueError('数据集没有样本')
    mean_loss, accuracy = (totals / sample_count).tolist()
    return mean_loss, accuracy


def train(model, num_epochs, train_dl, valid_dl, device, loss_fn, optimizer,
          patience=None, min_delta=0.0, on_epoch=None):
    """训练 num_epochs 轮，并在每轮结束时于验证集上评估。

    输入：model —— 待训练模型；num_epochs —— 轮数
          train_dl / valid_dl —— 训练 / 验证数据加载器
          device —— 计算设备；loss_fn —— 损失函数；optimizer —— 优化器
    输出：(loss_hist_train, loss_hist_valid, accuracy_hist_train, accuracy_hist_valid)
    """
    loss_hist_train, loss_hist_valid = [], []
    accuracy_hist_train, accuracy_hist_valid = [], []
    best_loss = float('inf')
    last_significant_loss = float('inf')
    best_state = None
    best_epoch = 0
    stale_epochs = 0
    for epoch in range(1, num_epochs + 1):
        started_at = perf_counter()
        train_loss, train_acc = run_epoch(model, train_dl, device, loss_fn, optimizer)
        valid_loss, valid_acc = run_epoch(model, valid_dl, device, loss_fn)
        loss_hist_train.append(train_loss)
        loss_hist_valid.append(valid_loss)
        accuracy_hist_train.append(train_acc)
        accuracy_hist_valid.append(valid_acc)
        print(f'Epoch {epoch:02d}/{num_epochs:02d} | Loss {train_loss:.4f}/{valid_loss:.4f} | '
              f'Acc {train_acc:.2%}/{valid_acc:.2%} | {perf_counter() - started_at:.2f}s', flush=True)
        if on_epoch is not None:
            on_epoch(epoch, model)
        if patience is not None:
            if valid_loss < best_loss:
                best_loss, best_epoch = valid_loss, epoch
                best_state = deepcopy(model.state_dict())
            # 只有 L_val < L_progress − min_delta 才重置计数，恢复时使用实际最低损失对应的参数。
            if valid_loss < last_significant_loss - min_delta:
                last_significant_loss = valid_loss
                stale_epochs = 0
            else:
                stale_epochs += 1
            if stale_epochs >= patience:
                print(f'Early stopping at epoch {epoch}', flush=True)
                break
    if best_state is not None:
        model.load_state_dict(best_state)
        print(f'Restored epoch {best_epoch} | Validation loss: {best_loss:.6f}', flush=True)
    return loss_hist_train, loss_hist_valid, accuracy_hist_train, accuracy_hist_valid

def plot_history(hist, output_path=None):
    """可视化训练过程中的损失和准确率。

    输入：train() 返回的 (loss_train, loss_valid, acc_train, acc_valid)
    输出：一张 1x2 的曲线图（左：损失，右：准确率）
    """
    x_arr = np.arange(len(hist[0])) + 1
    fig = plt.figure(figsize=(12, 4))
    ax = fig.add_subplot(1, 2, 1)
    ax.plot(x_arr, hist[0], '-o', label='Train loss')
    ax.plot(x_arr, hist[1], '--<', label='Validation loss')
    ax.legend(fontsize=15)
    ax.set_xlabel('Epoch', size=15)
    ax.set_ylabel('Loss', size=15)

    ax = fig.add_subplot(1, 2, 2)
    ax.plot(x_arr, hist[2], '-o', label='Train acc.')
    ax.plot(x_arr, hist[3], '--<', label='Validation acc.')
    ax.legend(fontsize=15)
    ax.set_xlabel('Epoch', size=15)
    ax.set_ylabel('Accuracy', size=15)

    save_or_show(fig, output_path)


def evaluate(model, test_dl, device):
    """在测试集上计算准确率。

    输入：model —— 已训练模型；test_dl —— 测试数据加载器；device —— 计算设备
    输出：测试准确率（0~1 的 Python float）
    """
    _, accuracy_test = run_epoch(model, test_dl, device)
    print(f'Test accuracy: {accuracy_test:.4f}', flush=True)
    return accuracy_test

def show_predictions(model, test_dl, device, output_path=None):
    """展示测试集开头至多 10 张图的预测结果。

    输入：model —— 已训练模型；test_dl —— 测试数据加载器；device —— 计算设备
    输出：一张 2x5 的图，每张图标出真值标签与预测的微笑概率
    """
    model.eval()
    samples, targets = [], []
    for features, labels in test_dl:
        samples.append(features)
        targets.append(labels)
        if sum(len(batch) for batch in samples) >= 10:
            break
    x_batch = torch.cat(samples)[:10]
    y_batch = torch.cat(targets)[:10]
    with torch.inference_mode():
        pred = model(x_batch.to(device, memory_format=torch.channels_last))[:, 0].cpu() * 100

    fig, axes = plt.subplots(2, 5, figsize=(13, 6.5))
    for ax in axes.flat[len(y_batch):]:
        ax.set_axis_off()
    for j in range(len(y_batch)):
        ax = axes.flat[j]
        ax.set_xticks([])
        ax.set_yticks([])
        ax.imshow(x_batch[j].cpu().permute(1, 2, 0))
        if y_batch[j] == 1:
            label = 'Smile'
        else:
            label = 'Not Smile'
        ax.set_xlabel(f'GT: {label}\nPr(Smile)={pred[j]:.0f}%', fontsize=12, labelpad=5)

    save_or_show(fig, output_path)


def save_or_show(fig, output_path):
    fig.tight_layout()
    if output_path is None:
        plt.show()
    else:
        fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='训练与测试卷积神经网络')
    parser.add_argument('--dataset', choices=('celeba', 'fashion'), default='celeba')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--epochs', type=int, default=32)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--dropout-position', choices=('early', 'late'), default='early')
    parser.add_argument('--patience', type=int)
    parser.add_argument('--min-delta', type=float, default=0.0)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--cpu-threads', type=int, default=6)
    parser.add_argument('--train-size', type=int, default=16_000)
    parser.add_argument('--valid-size', type=int, default=1_000)
    parser.add_argument('--test-size', type=int)
    parser.add_argument('--record-at', type=int, help='在指定的中间轮数保存一组测试结果')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.cpu_threads, args.train_size, args.valid_size) < 1:
        parser.error('轮数、批大小、线程数和样本量必须大于零')
    if args.workers < 0 or args.min_delta < 0 or (args.patience is not None and args.patience < 1):
        parser.error('请检查 workers、patience 与 min-delta 的取值')
    if args.test_size is not None and (args.test_size < 1 or args.dataset != 'celeba'):
        parser.error('--test-size 仅用于限制 CelebA 测试样本量，且必须大于零')
    if args.dataset == 'fashion' and args.train_size + args.valid_size > 60_000:
        parser.error('Fashion-MNIST 的训练集与验证集总数不能超过 60000')
    if args.record_at is not None and (args.output_dir is None or not 1 <= args.record_at < args.epochs):
        parser.error('--record-at 需要输出目录，且必须小于总轮数')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('当前 PyTorch 无法使用 CUDA')

    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    torch.set_num_threads(args.cpu_threads)
    root = Path(__file__).resolve().parent
    is_celeba = args.dataset == 'celeba'
    loader_options = dict(batch_size=args.batch_size, workers=args.workers, pin_memory=device.type == 'cuda',
                          train_size=args.train_size, valid_size=args.valid_size)
    if is_celeba:
        train_dl, valid_dl, test_dl = get_data_loaders(str(root), test_size=args.test_size, **loader_options)
    else:
        train_dl, valid_dl, test_dl = get_fashion_loaders(str(root / 'data'), **loader_options)

    torch.manual_seed(1)
    model = build_model(args.dropout_position, num_classes=1 if is_celeba else 10)
    model = model.to(device, memory_format=torch.channels_last)
    print(f'PyTorch {torch.__version__} | Device: {device} | CUDA: {torch.version.cuda}', flush=True)
    print(f'Train/validation/test: {len(train_dl.dataset)}/{len(valid_dl.dataset)}/{len(test_dl.dataset)}', flush=True)
    print(model, flush=True)

    loss_fn = nn.BCELoss() if is_celeba else nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    torch.manual_seed(1)
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)

    started_at = perf_counter()
    record_seconds = 0.0

    def record_intermediate(epoch, current_model):
        nonlocal record_seconds
        if epoch != args.record_at:
            return
        record_started = perf_counter()
        # 额外测试不改变后续训练用的 CPU 随机序列。
        with torch.random.fork_rng(devices=[]):
            save_evaluation(current_model, test_dl, device, is_celeba,
                            args.output_dir / f'epoch_{epoch}', record_started - started_at)
        record_seconds = perf_counter() - record_started

    hist = train(model, args.epochs, train_dl, valid_dl, device, loss_fn, optimizer,
                 args.patience, args.min_delta, record_intermediate if args.record_at is not None else None)
    training_seconds = perf_counter() - started_at - record_seconds
    save_evaluation(model, test_dl, device, is_celeba, args.output_dir, training_seconds)
    if args.output_dir is not None:
        save_history(hist, args.output_dir)
        if args.record_at is not None and args.record_at <= len(hist[0]):
            save_history(tuple(series[:args.record_at] for series in hist),
                         args.output_dir / f'epoch_{args.record_at}')
    else:
        plot_history(hist)


def save_evaluation(model, test_dl, device, is_celeba, output_dir, training_seconds):
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
    test_acc = evaluate(model, test_dl, device)
    print(f'Training time: {training_seconds:.2f}s', flush=True)
    if is_celeba:
        show_predictions(model, test_dl, device, output_dir / 'predictions.png' if output_dir else None)
    if output_dir is not None:
        (output_dir / 'summary.json').write_text(
            json.dumps({'test_accuracy': test_acc, 'training_seconds': training_seconds}, indent=2),
            encoding='utf-8',
        )


def save_history(hist, output_dir):
    plot_history(hist, output_dir / 'history.png')
    with (output_dir / 'history.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['epoch', 'train_loss', 'valid_loss', 'train_accuracy', 'valid_accuracy'])
        for epoch, metrics in enumerate(zip(*hist), 1):
            writer.writerow([epoch, *metrics])


if __name__ == "__main__":
    main()
