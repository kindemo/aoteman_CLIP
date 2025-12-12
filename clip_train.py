# clip_finetune_train.py
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm
from transformers import CLIPProcessor

from clip_model import CLIPClassifier

# ==================== 配置区 ====================
os.environ["TOKENIZERS_PARALLELISM"] = "false"
data_root = "/root/autodl-tmp/aoteman_teacher/" # 你的数据集路径

batch_size = 32
epochs = 20
lr = 3e-5                 # 比原来 5e-5 再稍微小一点点
weight_decay = 0.1        # 稍微加大一点，防止过拟合
logit_scale = 0.01

save_path = "./clip_classifier_best.pth"


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using {device}")

    # 手动预处理
    def clip_transform(is_train=True):
        if is_train:
            return transforms.Compose([
                transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.RandAugment(num_ops=2, magnitude=9),  # 轻度 RandAugment
                transforms.ColorJitter(0.3, 0.3, 0.3),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                                     std=[0.26862954, 0.26130258, 0.27577711])
            ])
        else:
            # 模拟CLIP预处理
            return transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                                     std=[0.26862954, 0.26130258, 0.27577711])
            ])

    def create_clip_transform():
        # 创建CLIPProcessor实例
        processor = CLIPProcessor.from_pretrained("/root/pythonProject/aoteman_clip/rely/clip-vit-base-patch32/")

        def transform(images):
            # 处理单个图像或图像列表
            if isinstance(images, list):
                # 批量处理
                inputs = processor(images=images, return_tensors="pt", padding=True)
                return inputs["pixel_values"]
            else:
                # 单个图像处理
                inputs = processor(images=images, return_tensors="pt")
                return inputs["pixel_values"].squeeze(0)

        return transform


    # 包含数据增强
    train_dataset = datasets.ImageFolder(os.path.join(data_root, "train"),
                                         transform=clip_transform(is_train=True))
    val_dataset = datasets.ImageFolder(os.path.join(data_root, "val"),
                                       transform=clip_transform(is_train=False))

    # 官方预处理步骤
    # train_transform = create_clip_transform()
    # val_transform = create_clip_transform()
    # train_dataset = datasets.ImageFolder(os.path.join(data_root, "train"), transform=train_transform)
    # val_dataset = datasets.ImageFolder(os.path.join(data_root, "val"), transform=val_transform)

    # # 自动获取类别名
    actual_class_names = train_dataset.classes

    print("Detected classes:", actual_class_names)
    assert len(actual_class_names) == 4, "必须正好4个类别"

    # cpu适用
    # train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
    #                           num_workers=0,  # Windows下禁用多进程，避免子进程启动耗时
    #                           pin_memory=False,  # num_workers=0时，pin_memory无意义，反而增加开销
    #                           persistent_workers=False)  # 无进程时无需持久化
    # val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
    #                         num_workers=0,
    #                         pin_memory=False)

    # 服务端gpu适用
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=4,
                              pin_memory=True,
                              persistent_workers=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=1,
                            pin_memory=True)

    # 创建模型（推荐用文本特征方式，对小样本+不平衡极强）
    model = CLIPClassifier(class_names=actual_class_names, use_text_features=True).to(device)

    optimizer = optim.AdamW([
        {"params": model.learnable_projection.parameters(), "lr": lr},  # 主力
        {"params": model.clip.logit_scale, "lr": logit_scale},  # 温度也一起学
    ], weight_decay=0.05)

    # optimizer = Lion(model.learnable_projection.parameters(), lr=1e-4, weight_decay=0.05)

    import torch.nn.functional as F
    # class FocalLoss(nn.Module):
    #     def __init__(self, gamma=2.0, alpha=None, label_smoothing=0.1):
    #         super().__init__()
    #         self.gamma = gamma
    #         self.alpha = alpha
    #         self.label_smoothing = label_smoothing
    #
    #     def forward(self, logits, targets):
    #         # 确保输入正确
    #         if self.alpha is not None and isinstance(self.alpha, torch.Tensor):
    #             self.alpha = self.alpha.to(logits.device)
    #
    #         # 标签平滑
    #         num_classes = logits.size(1)
    #         targets_one_hot = torch.zeros_like(logits).scatter_(1, targets.unsqueeze(1), 1.0)
    #
    #         if self.label_smoothing > 0:
    #             targets_one_hot = targets_one_hot * (1 - self.label_smoothing) + self.label_smoothing / num_classes
    #
    #         # 计算focal loss
    #         log_softmax = F.log_softmax(logits, dim=1)
    #         ce_loss = -targets_one_hot * log_softmax
    #         pt = torch.exp(-ce_loss)
    #
    #         focal_loss = ((1 - pt) ** self.gamma) * ce_loss
    #
    #         if self.alpha is not None:
    #             alpha_weight = self.alpha[targets].unsqueeze(1)
    #             focal_loss = alpha_weight * focal_loss
    #
    #         return focal_loss.sum(dim=1).mean()


    # 处理类别不平衡：使用加权交叉熵

    from collections import Counter
    labels = [label for _, label in train_dataset.samples]
    class_counts = Counter(labels)
    class_weights = [1.0 / class_counts[i] for i in range(4)]
    class_weights = torch.tensor(class_weights, dtype=torch.float).to(device)
    # criterion = nn.CrossEntropyLoss(weight=class_weights)

    # 标签平滑防止过于自信 （加权交叉熵）
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.125)

    # Focal + smooth
    # criterion = FocalLoss(gamma=2.0, alpha=class_weights, label_smoothing=0.12)

    best_acc = 0.0
    early_stop_triggered = False  # 早停标志

    for epoch in range(epochs):
        # 检查是否已经触发早停
        if early_stop_triggered:
            print("训练已提前停止，因为达到了100%准确率")
            break

        # Train
        model.train()
        running_loss = 0.0
        train_bar = tqdm(train_loader, desc=f"Train {epoch+1}/{epochs}")
        for images, labels in train_bar:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            train_bar.set_postfix(loss=loss.item())

        # Validate
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc="Valid"):
                images = images.to(device)
                labels = labels.to(device)
                logits = model(images)
                pred = logits.argmax(dim=1)
                correct += (pred == labels).sum().item()
                total += labels.size(0)

        acc = correct / total
        print(f"\n[Epoch {epoch+1}] TrainLoss: {running_loss/len(train_loader):.4f} | Val Acc: {acc:.4f}")

        # 保存最后出现的最好模型
        if acc > best_acc and not (acc == 1.0):
            best_acc = acc
            torch.save({
                'model_state_dict': model.state_dict(),
                'class_names': actual_class_names,
                'logit_scale': model.clip.logit_scale.item(),
            }, save_path)
            print(f"New best model saved! Acc: {best_acc:.4f}")

        # 早停机制：当准确率达到100%时
        if acc >= 1.0:  # 使用>=1.0来确保100%准确率被捕获
            print("🎉 Achieve 100% validation accuracy! Save the model and stop training.")
            torch.save({
                'model_state_dict': model.state_dict(),
                'class_names': actual_class_names,
                'logit_scale': model.clip.logit_scale.item(),
            }, save_path)
            print(f"100%准确率模型已保存至: {save_path}")
            early_stop_triggered = True  # 设置早停标志

    if not early_stop_triggered:
        print("Training finished! Best acc:", best_acc)
    else:
        print("Training stopped early due to achieving 100% accuracy!")

if __name__ == '__main__':
    main()
