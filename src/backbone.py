import open_clip
import torch.nn as nn
from transformers import AutoConfig, AutoImageProcessor, AutoModel, CLIPVisionModel


class _OpenCLIPVisualWrapper(nn.Module):
    """Wraps an OpenCLIP model to expose image-only feature extraction."""

    def __init__(self, clip_model):
        super().__init__()
        self.clip_model = clip_model

    def forward(self, images):
        return self.clip_model.encode_image(images)


def load_backbone(model_name="google/vit-base-patch16-224"):
    """Loads a pretrained vision backbone, processor/preprocess, and embedding dimension."""
    normalized_name = model_name.lower()

    if "biomedclip" in normalized_name or normalized_name.startswith("hf-hub:"):
        hub_id = model_name if model_name.startswith("hf-hub:") else f"hf-hub:{model_name}"
        clip_model, preprocess_val = open_clip.create_model_and_transforms(hub_id)
        backbone = _OpenCLIPVisualWrapper(clip_model)
        embed_dim = clip_model.visual.output_dim
        return backbone, preprocess_val, embed_dim

    config = AutoConfig.from_pretrained(model_name)
    processor = AutoImageProcessor.from_pretrained(model_name)

    if config.model_type == "clip":
        model = CLIPVisionModel.from_pretrained(model_name)
        embed_dim = model.config.hidden_size
    else:
        model = AutoModel.from_pretrained(model_name)
        embed_dim = model.config.hidden_size

    return model, processor, embed_dim
