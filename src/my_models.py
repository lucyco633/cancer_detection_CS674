import open_clip
import torch.nn as nn
from transformers import AutoConfig, AutoImageProcessor, AutoModel, CLIPVisionModel
from backbone import _OpenCLIPVisualWrapper, load_backbone
import torch

# ==============================================================================
# 1. FEATURE EXTRACTION & EMBEDDING UTILITIES (For Prototypical Few-Shot)
# ==============================================================================

def encode_features(backbone, images):
    try:
        outputs = backbone(images)
    except TypeError:
        outputs = backbone(pixel_values=images)

    # Raw tensor (e.g., _OpenCLIPVisualWrapper) -> (B, embed_dim)
    if isinstance(outputs, torch.Tensor):
        return outputs

    # Hugging Face outputs
    if getattr(outputs, "pooler_output", None) is not None:
        return outputs.pooler_output

    if hasattr(outputs, "last_hidden_state"):
        return outputs.last_hidden_state[:, 0]

    raise TypeError(f"Unexpected backbone output type: {type(outputs)}")


def extract_embeddings(backbone, dataloader, device):
    backbone.eval()
    feat_chunks = []
    label_chunks = []

    with torch.no_grad():
        for imgs, lbls in dataloader:
            imgs = imgs.to(device, non_blocking=True)
            feats = encode_features(backbone, imgs)
            feat_chunks.append(feats.cpu())
            label_chunks.append(torch.as_tensor(lbls))

    embeddings = torch.cat(feat_chunks, dim=0)
    all_labels = torch.cat(label_chunks, dim=0)

    return embeddings, all_labels

#
#
# ==============================================================================
# 2. LORA FINE-TUNING MODEL (Pretrained Backbone + PEFT LoRA + Linear Head)
# ==============================================================================
#
# resolve_lora_target_modules(backbone, target_modules=None):
#   If target_modules is explicitly provided:
#     return target_modules
#   Otherwise infer or default by backbone architecture:
#     - For CLIPVisionModel ("clip"): attention linear projections (e.g., ["q_proj", "v_proj"])
#     - For Hugging Face ViT / DINOv2 (e.g., google/vit-base-patch16-224, owkin/phikon-v2):
#         match attention/MLP linear names (e.g., ["query", "value"] or ["qkv", "proj"] - verify via named_modules())
#     - For _OpenCLIPVisualWrapper (BiomedCLIP):
#         inspect named_modules() inside backbone.clip_model.visual and pass matching linear layer names
#
# LoRAViTClassifier(model_name, num_classes=5, r=8, lora_alpha=16, lora_dropout=0.1, target_modules=None):
#   Inherit from nn.Module
#   __init__:
#     Call base_backbone, processor_or_preprocess, embed_dim = load_backbone(model_name=model_name)
#     Resolve modules = resolve_lora_target_modules(base_backbone, target_modules)
#     Build LoraConfig(
#       r=r,
#       lora_alpha=lora_alpha,
#       lora_dropout=lora_dropout,
#       bias="none",
#       target_modules=modules,
#     )
#     Wrap pretrained backbone:
#       self.backbone = get_peft_model(base_backbone, lora_config)
#       (base backbone weights remain frozen; only LoRA adapter parameters require grad)
#     Create trainable classifier head using embed_dim from load_backbone:
#       self.head = nn.Linear(embed_dim, num_classes)
#     Store self.processor = processor_or_preprocess and self.embed_dim = embed_dim if needed
#
#   get_embeddings(x):
#     Return encode_features(self.backbone, x)    # shape (B, embed_dim)
#
#   forward(x):
#     feats = self.get_embeddings(x)             # shape (B, embed_dim)
#     return self.head(feats)                    # logits of shape (B, num_classes)
#
#
# ==============================================================================
# 3. OPTIONAL INSPECTION / OPTIMIZER HELPERS
# ==============================================================================
#
# get_trainable_params(model):
#   Return [p for p in model.parameters() if p.requires_grad]
#   (passes only LoRA adapter weights + classification head to optimizer)
#
# list_linear_module_names(backbone):
#   Iterate over name, module in backbone.named_modules():
#     If isinstance(module, nn.Linear):
#       collect name
#   Return list of names (helpful for confirming LoRA target_modules per model)


