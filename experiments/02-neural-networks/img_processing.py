"""CelebA 图像增强演示：确定性增强与随机增强的可视化对比。

运行方式：python img_processing.py
"""

import argparse
from pathlib import Path

import torch
import torchvision
from torchvision import transforms
import matplotlib.pyplot as plt

# CelebA 数据集根目录（需事先下载并解压，目录下应有 celeba 相关的标注与图像文件）
IMAGE_PATH = str(Path(__file__).resolve().parent)


def load_train_dataset(image_path=IMAGE_PATH):
    """加载 CelebA 训练集。

    输入：image_path —— 数据集根目录
    输出：CelebA 数据集对象，dataset[i] 返回 (PIL 图像, 40 维属性标签)
    """
    dataset = torchvision.datasets.CelebA(
        image_path, split="train", target_type="attr", download=False
    )
    print("Train set:", len(dataset))
    return dataset


def show_deterministic_augmentation(dataset):
    """确定性增强：变换参数固定，对同一张图的每次变换结果都相同。为显示正常，图题用英文

    输入：CelebA 数据集对象
    输出：2 行 5 列对比图（上排原图，下排增强结果）
    """
    fig = plt.figure(figsize=(16, 8.5))

    # 第1列：按边界框裁剪，参数依次为 left, top, height, width
    ax = fig.add_subplot(2, 5, 1)
    img, attr = dataset[0]
    ax.set_title("Crop to a \nbounding-box", size=15)
    ax.imshow(img)
    ax = fig.add_subplot(2, 5, 6)
    img_cropped = transforms.functional.crop(img, 50, 20, 128, 128)
    ax.imshow(img_cropped)

    # 第2列：水平翻转
    ax = fig.add_subplot(2, 5, 2)
    img, attr = dataset[1]
    ax.set_title("Flip (horizontal)", size=15)
    ax.imshow(img)
    ax = fig.add_subplot(2, 5, 7)
    img_flipped = transforms.functional.hflip(img)
    ax.imshow(img_flipped)

    # 第3列：调整对比度，输出 = mean + contrast_factor * (输入 - mean)
    ax = fig.add_subplot(2, 5, 3)
    img, attr = dataset[2]
    ax.set_title("Adjust contrast", size=15)
    ax.imshow(img)
    ax = fig.add_subplot(2, 5, 8)
    img_adj_contrast = transforms.functional.adjust_contrast(img, contrast_factor=2)
    ax.imshow(img_adj_contrast)

    # 第4列：调整亮度，输出 = brightness_factor * 输入
    ax = fig.add_subplot(2, 5, 4)
    img, attr = dataset[3]
    ax.set_title("Adjust brightness", size=15)
    ax.imshow(img)
    ax = fig.add_subplot(2, 5, 9)
    img_adj_brightness = transforms.functional.adjust_brightness(img, brightness_factor=1.3)
    ax.imshow(img_adj_brightness)

    # 第5列：保留原图中心约 70% 的宽度和高度，再缩放到原尺寸。
    ax = fig.add_subplot(2, 5, 5)
    img, attr = dataset[4]
    ax.set_title("Center crop\nand resize", size=15)
    ax.imshow(img)
    ax = fig.add_subplot(2, 5, 10)
    width, height = img.size
    img_center_crop = transforms.functional.center_crop(img, [round(0.7 * height), round(0.7 * width)])
    img_resized = transforms.functional.resize(img_center_crop, size=(height, width))
    ax.imshow(img_resized)

    return fig


def show_random_augmentation(dataset):
    """随机增强：RandomCrop → RandomHorizontalFlip → Resize 三步串行。为显示正常，图题用英文

    输入：CelebA 数据集对象
    输出：3 行 4 列图，每行一个样本的三步变换结果
    """
    torch.manual_seed(1)  # 固定随机种子，使随机增强结果可复现

    fig = plt.figure(figsize=(14, 12))
    for i, (img, attr) in enumerate(dataset):
        ax = fig.add_subplot(3, 4, i * 4 + 1)
        ax.imshow(img)
        if i == 0:
            ax.set_title("Orig.", size=15)

        # 第1步：随机裁切到 178x178
        ax = fig.add_subplot(3, 4, i * 4 + 2)
        img_cropped = transforms.Compose([transforms.RandomCrop([178, 178])])(img)
        ax.imshow(img_cropped)
        if i == 0:
            ax.set_title("Step 1: Random crop", size=15)

        # 第2步：以 0.5 的概率随机水平翻转
        ax = fig.add_subplot(3, 4, i * 4 + 3)
        img_flip = transforms.Compose([transforms.RandomHorizontalFlip()])(img_cropped)
        ax.imshow(img_flip)
        if i == 0:
            ax.set_title("Step 2: Random flip", size=15)

        # 第3步：缩放到 128x128
        ax = fig.add_subplot(3, 4, i * 4 + 4)
        img_resized = transforms.functional.resize(img_flip, size=(128, 128))
        ax.imshow(img_resized)
        if i == 0:
            ax.set_title("Step 3: Resize", size=15)

        # 只展示前 3 个样本，对应 3 行子图
        if i == 2:
            break

    return fig


def main():
    parser = argparse.ArgumentParser(description='可视化 CelebA 的确定性与随机数据增强')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    dataset = load_train_dataset()
    figures = [
        (show_deterministic_augmentation(dataset), 'deterministic_augmentation.png'),
        (show_random_augmentation(dataset), 'random_augmentation.png'),
    ]
    for fig, _ in figures:
        for ax in fig.axes:
            ax.set_axis_off()
        fig.tight_layout()
    if args.output_dir is None:
        plt.show()
    else:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for fig, filename in figures:
            fig.savefig(args.output_dir / filename, dpi=150)
            plt.close(fig)


if __name__ == "__main__":
    main()
