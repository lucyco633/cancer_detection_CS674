from transformers import ViTImageProcessor, ViTForImageClassification, ViTModel
from PIL import Image
import requests
import torch.nn as nn


def vit_backbone(model_name='google/vit-base-patch16-224'):
    processor = ViTImageProcessor.from_pretrained(model_name)
    model = ViTModel.from_pretrained(model_name, add_pooling_layer=False)
    return model, processor



class LinearProbe(nn.Module):
    def __init__(self, backbone, num_classes, feature="cls"):
        super().__init__()
        self.backbone = backbone
        self.feature = feature
        embed_dim = backbone.config.hidden_size   # 768 for ViT-B
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, pixel_values):
        tokens = self.backbone(pixel_values=pixel_values).last_hidden_state
        feats = tokens[:, 0] if self.feature == "cls" else tokens[:, 1:].mean(dim=1)
        return self.head(feats)
        

def train_linear_probe():
    backbone, processor = vit_backbone()
    probe = LinearProbe(backbone, num_classes=5) # num_classes hardcoded as 5 because there are 5 types of cells in the sipakmed dataset

    for p in probe.backbone.parameters():
        p.requires_grad = False

    return None



processor = ViTImageProcessor.from_pretrained('google/vit-base-patch16-224')
model = ViTForImageClassification.from_pretrained('google/vit-base-patch16-224')

inputs = processor(images=image, return_tensors="pt")
outputs = model(**inputs)
logits = outputs.logits
# model predicts one of the 1000 ImageNet classes
predicted_class_idx = logits.argmax(-1).item()
print("Predicted class:", model.config.id2label[predicted_class_idx])

