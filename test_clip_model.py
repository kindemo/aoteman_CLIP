# test_clip_model.py
import torch
import os
from PIL import Image
from torchvision import transforms
from transformers import CLIPProcessor

from clip_model import CLIPClassifier

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main(test_folder):
    # 加载模型
    checkpoint = torch.load("clip_classifier_best.pth", map_location=device)
    class_names = checkpoint['class_names']

    model = CLIPClassifier(class_names=class_names, use_text_features=True).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # 使用CLIPProcessor进行官方预处理
    processor = CLIPProcessor.from_pretrained("/root/pythonProject/aoteman_clip/rely/clip-vit-base-patch32/")

    print(f"Loaded model with {len(class_names)} classes: {class_names}")
    print(f"Testing on folder: {test_folder}")
    print("-" * 50)

    # 统计结果
    total_images = 0
    correct_predictions = 0
    class_stats = {name: {"total": 0, "correct": 0} for name in class_names}

    # 新增：记录分类错误的文件
    misclassified_files = []

    # 遍历测试文件夹
    for class_name in class_names:
        class_folder = os.path.join(test_folder, class_name)

        if not os.path.exists(class_folder):
            print(f"Warning: Class folder '{class_folder}' not found, skipping...")
            continue

        print(f"Processing class: {class_name}")

        # 获取文件夹中的所有图片文件
        image_files = [f for f in os.listdir(class_folder)
                       if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]

        if not image_files:
            print(f"  No images found in {class_folder}")
            continue

        # 批量处理图片
        batch_size = 32  # 可以根据GPU内存调整
        for i in range(0, len(image_files), batch_size):
            batch_files = image_files[i:i + batch_size]
            batch_images = []
            batch_paths = []

            # 加载图片
            for img_file in batch_files:
                img_path = os.path.join(class_folder, img_file)
                try:
                    img = Image.open(img_path).convert("RGB")
                    batch_images.append(img)
                    batch_paths.append(img_path)
                except Exception as e:
                    print(f"Error loading {img_file}: {e}")
                    continue

            if not batch_images:
                continue

            # 将张量列表堆叠成批次张量
            # batch_tensor = torch.stack(batch_images).to(device)

            # 使用CLIPProcessor进行预处理
            inputs = processor(images=batch_images, return_tensors="pt", padding=True)
            batch_tensor = inputs["pixel_values"].to(device)

            # 预测
            with torch.no_grad():
                logits = model(batch_tensor)
                probs = torch.softmax(logits, dim=1)
                pred_indices = probs.argmax(dim=1).cpu().numpy()
                confidence_scores = probs.max(dim=1).values.cpu().numpy()
                all_probs = probs.cpu().numpy()

            # 统计结果
            for j, pred_idx in enumerate(pred_indices):
                true_class = class_name
                pred_class = class_names[pred_idx]
                confidence = confidence_scores[j]

                total_images += 1
                class_stats[true_class]["total"] += 1

                if true_class == pred_class:
                    correct_predictions += 1
                    class_stats[true_class]["correct"] += 1
                else:
                    # 记录错误分类的文件信息
                    misclassified_info = {
                        'file_path': batch_paths[j],
                        'true_class': true_class,
                        'predicted_class': pred_class,
                        'confidence': confidence,
                        'all_probabilities': {class_names[k]: float(all_probs[j][k]) for k in range(len(class_names))}
                    }
                    misclassified_files.append(misclassified_info)

                # 可选：打印每个图片的预测结果（如果测试集很大可以注释掉）
                # print(f"  {batch_files[j]}: True={true_class}, Pred={pred_class} ({confidence:.2%})")

        # 打印当前类的进度
        if class_stats[class_name]["total"] > 0:
            acc = class_stats[class_name]["correct"] / class_stats[class_name]["total"]
            print(
                f"  {class_name}: {class_stats[class_name]['correct']}/{class_stats[class_name]['total']} ({acc:.2%})")

    print("-" * 50)
    print("TEST RESULTS SUMMARY:")
    print(f"Total images processed: {total_images}")
    print(f"Overall accuracy: {correct_predictions}/{total_images} ({correct_predictions / total_images:.2%})")
    print(f"Misclassified images: {len(misclassified_files)}")
    print()

    # 打印每个类的详细统计
    print("Per-class accuracy:")
    for class_name in class_names:
        if class_stats[class_name]["total"] > 0:
            correct = class_stats[class_name]["correct"]
            total = class_stats[class_name]["total"]
            accuracy = correct / total if total > 0 else 0
            print(f"  {class_name}: {correct}/{total} ({accuracy:.2%})")
        else:
            print(f"  {class_name}: 0/0 (N/A)")

    # 新增：保存错误分类的文件信息
    if misclassified_files:
        error_log_file = "misclassified_images.txt"
        with open(error_log_file, 'w', encoding='utf-8') as f:
            f.write("Misclassified Images Report\n")
            f.write("=" * 50 + "\n")
            f.write(f"Total misclassified: {len(misclassified_files)}\n")
            f.write(
                f"Overall accuracy: {correct_predictions}/{total_images} ({correct_predictions / total_images:.2%})\n\n")

            f.write("Misclassified files:\n")
            f.write("-" * 30 + "\n")

            for i, error in enumerate(misclassified_files, 1):
                f.write(f"{i}. File: {error['file_path']}\n")
                f.write(f"   True class: {error['true_class']}\n")
                f.write(f"   Predicted class: {error['predicted_class']}\n")
                f.write(f"   Confidence: {error['confidence']:.2%}\n")

                # 可选：输出所有类别的概率（如果类别不多可以保留）
                if len(class_names) <= 10:  # 只在类别数较少时输出所有概率
                    f.write("   All probabilities:\n")
                    for cls_name, prob in error['all_probabilities'].items():
                        f.write(f"     {cls_name}: {prob:.2%}\n")

                f.write("\n")

        print(f"\nMisclassified images saved to: {error_log_file}")

        # 同时在控制台输出前几个错误分类示例
        print("\nFirst 10 misclassified examples:")
        print("-" * 40)
        for i, error in enumerate(misclassified_files[:10]):
            print(f"{i + 1}. {os.path.basename(error['file_path'])}")
            print(f"   True: {error['true_class']} → Predicted: {error['predicted_class']} ({error['confidence']:.2%})")
    else:
        print("\nNo misclassified images! Perfect accuracy.")


if __name__ == "__main__":
    path_aoteman = "/root/autodl-tmp/aoteman_teacher/test/"

    if not os.path.exists(path_aoteman):
        print(f"Error: Test folder '{path_aoteman}' does not exist!")
        exit(1)

    main(path_aoteman)