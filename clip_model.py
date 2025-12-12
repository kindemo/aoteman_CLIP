# clip_model.py
import torch
import torch.nn as nn
from transformers import CLIPProcessor, CLIPModel, CLIPTokenizerFast

# model_name = "clip-vit-base-patch32"
model_name = "/root/pythonProject/aoteman_clip/rely/clip-vit-base-patch32/"

class CLIPClassifier(nn.Module):
    def __init__(self, class_names, use_text_features=True):
        super().__init__()

        self.clip = CLIPModel.from_pretrained(model_name)
        self.use_text_features = use_text_features
        self.class_names = class_names

        self.processor = CLIPProcessor.from_pretrained(
            model_name,
            use_fast=True,  # ← 强制使用快速 tokenizer
            dtype=torch.float32
        )
        self.tokenizer = self.processor.tokenizer  # ← 直接复用 processor 里的 fast tokenizer

        if use_text_features:
            # 冻结图像编码器，只训练一个可学习的投影头（推荐小数据集）
            for param in self.clip.vision_model.parameters():
                param.requires_grad = False
            for param in self.clip.visual_projection.parameters():
                param.requires_grad = False

            # 5. 投影头两层轻量MLP（效果更好）
            self.learnable_projection = nn.Sequential(
                nn.Linear(512, 512),
                nn.ReLU(),
                nn.Linear(512, 512)
            )

            # 基础的文本提示
            # prompts = {
            #     "Taro": "Ultraman Taro with two horns on head",  # 泰罗有角
            #     "Tiga": "Ultraman Tiga with a purple Color Timer.",  # 迪迦紫色灯
            #     "jack": "Ultraman Jack with red and silver color and sometimes with bracelet weapon",  # 杰克有超手镯
            #     "seven": "Ultraman Seven with green circular helmet crest and ice cream head"  # 赛文有头镨
            # }

            # 差异化更强的提示：
            prompts = {
                "Taro": "Ultraman Taro with two horns on head and orange-yellow compound eyes",
                # 泰罗：双角 + 橙黄复眼（这俩组合一秒认出，绝不撞车）

                "Tiga": "Ultraman Tiga with purple Color Timer and red-purple-silver body with double V-shaped patterns",
                # 迪迦：紫色灯 + 红紫银配色 + 胸口/腹部双V（最经典说法就是“双V迪迦”）

                "jack": "Ultraman Jack with red-silver striped body (sometimes orange-silver body), tall silver stripe from nose to crest, and sometimes an Ultra Bracelet",
                # 杰克：身体有红色银色条纹 + 鼻子到头顶有高银色条纹 + 戴超手镯”

                "seven": "Ultraman Seven with broom head (pointed crest), shoulder armor capsules and inverted Y-shaped patterns on chest"
                # 赛文最准三连：
                # 1. 扫把头（国内20年老梗，官方都认）
                # 2. 肩膀两块锁子甲（护肩胶囊）
                # 3. 反Y字（胸口到肚子那条倒Y形花纹）
            }


            # 文本特征在训练时动态计算（更准），也可以提前缓存
            with torch.no_grad():
                text_inputs = self.tokenizer([prompts[c] for c in class_names], padding=True, return_tensors="pt")
                text_features = self.clip.get_text_features(**text_inputs)
                text_features = text_features / text_features.norm(p=2, dim=-1, keepdim=True)
                self.register_buffer("text_features", text_features)
        else:
            # 直接加线性分类头（传统微调方式）
            self.classifier = nn.Linear(self.clip.vision_model.config.hidden_size, len(class_names))


    def forward(self, images):
        # images: PIL list or tensor batch
        if not isinstance(images, torch.Tensor):
            inputs = self.processor(images=images, return_tensors="pt", padding=True)
            pixel_values = inputs["pixel_values"].to(self.clip.device)
        else:
            pixel_values = images

        image_features = self.clip.get_image_features(pixel_values)
        image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)

        if self.use_text_features:
            # 让视觉特征通过可学习投影
            image_features = self.learnable_projection(image_features)
            image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
            # 余弦相似度 → logits
            logits = image_features @ self.text_features.T * self.clip.logit_scale.exp()
        else:
            logits = self.classifier(image_features)
        return logits