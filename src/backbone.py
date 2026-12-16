import open_clip
import torch.nn as nn
from transformers import AutoConfig, AutoImageProcessor, AutoModel, CLIPVisionModel
import torch


def _infer_visual_embed_dim(visual_module) -> int:
    """Infers output embedding width from a forward probe on CPU."""
    was_training = visual_module.training
    visual_module.eval()
    try:
        dummy = torch.zeros(1, 3, 224, 224, dtype=torch.float32)
        with torch.no_grad():
            out = visual_module(dummy)
        if isinstance(out, (tuple, list)):
            out = out[0]
        if hasattr(out, "shape") and out.ndim >= 2:
            return int(out.shape[-1])
    finally:
        visual_module.train(was_training)

    raise AttributeError(
        f"Could not infer embedding dimension for {type(visual_module).__name__}."
    )


def load_backbone(model_name="google/vit-base-patch16-224"):
    """Loads a pretrained vision backbone, processor/preprocess, and embedding dimension."""
    normalized_name = model_name.lower()

    if "biomedclip" in normalized_name or normalized_name.startswith("hf-hub:"):
        hub_id = model_name if model_name.startswith("hf-hub:") else f"hf-hub:{model_name}"
        clip_model, _, preprocess_val = open_clip.create_model_and_transforms(hub_id)
        visual = clip_model.visual
        embed_dim = _infer_visual_embed_dim(visual)
        return visual, preprocess_val, embed_dim

    config = AutoConfig.from_pretrained(model_name)
    processor = AutoImageProcessor.from_pretrained(model_name)

    if config.model_type == "clip":
        model = CLIPVisionModel.from_pretrained(model_name)
    else:
        model = AutoModel.from_pretrained(model_name)

    embed_dim = int(model.config.hidden_size)
    return model, processor, embed_dim


class _OpenCLIPVisualWrapper(nn.Module):
    """Wraps an OpenCLIP model to expose image-only feature extraction."""

    def __init__(self, clip_model):
        super().__init__()
        self.clip_model = clip_model

    def forward(self, images):
        return self.clip_model.encode_image(images)


# def _infer_visual_embed_dim(clip_model, visual_module) -> int:
#     """Infers the output embedding dimension for an OpenCLIP/TimmModel visual encoder."""
#     for attr in ("output_dim", "embed_dim"):
#         val = getattr(visual_module, attr, None)
#         if isinstance(val, int) and val > 0:
#             return val

#     trunk = getattr(visual_module, "trunk", None)
#     if trunk is not None:
#         num_classes = getattr(trunk, "num_classes", 0)
#         num_features = getattr(trunk, "num_features", None)
#         if isinstance(num_classes, int) and num_classes > 0:
#             return num_classes
#         if isinstance(num_features, int) and num_features > 0:
#             return num_features

#     # Probe with a dummy 224x224 tensor on CPU so embed_dim matches the actual forward output
#     was_training = visual_module.training
#     visual_module.eval()
#     try:
#         dummy = torch.zeros(1, 3, 224, 224)
#         with torch.no_grad():
#             out = visual_module(dummy)
#         if isinstance(out, (tuple, list)):
#             out = out[0]
#         if hasattr(out, "shape") and out.ndim >= 2:
#             return int(out.shape[-1])
#     finally:
#         visual_module.train(was_training)

#     raise AttributeError(
#         f"Could not determine embedding dimension for visual module {type(visual_module).__name__}."
#     )


# def load_backbone(model_name="google/vit-base-patch16-224"):
#     """Loads a pretrained vision backbone, processor/preprocess, and embedding dimension."""
#     normalized_name = model_name.lower()

#     if "biomedclip" in normalized_name or normalized_name.startswith("hf-hub:"):
#         hub_id = model_name if model_name.startswith("hf-hub:") else f"hf-hub:{model_name}"
#         clip_model, _, preprocess_val = open_clip.create_model_and_transforms(hub_id)
#         visual = clip_model.visual
#         embed_dim = _infer_visual_embed_dim(clip_model, visual)
#         return visual, preprocess_val, embed_dim

#     config = AutoConfig.from_pretrained(model_name)
#     processor = AutoImageProcessor.from_pretrained(model_name)

#     if config.model_type == "clip":
#         model = CLIPVisionModel.from_pretrained(model_name)
#         embed_dim = model.config.hidden_size
#     else:
#         model = AutoModel.from_pretrained(model_name)
#         embed_dim = model.config.hidden_size

#     return model, processor, embed_dim
