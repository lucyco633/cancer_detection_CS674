import open_clip
import torch.nn as nn
from transformers import AutoConfig, AutoImageProcessor, AutoModel, CLIPVisionModel
from backbone import _OpenCLIPVisualWrapper, load_backbone
import torch
from peft import LoraConfig, get_peft_model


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

def suggest_lora_target_modules(backbone: nn.Module) -> list[str]:
    """
    Selects LoRA target `nn.Linear` module names that actually exist in `backbone`.
    """
    available_linear_leaves = {
        name.split(".")[-1]
        for name, module in backbone.named_modules()
        if isinstance(module, nn.Linear)
    }

    cls_name = type(backbone).__name__.lower()

    if "clipvision" in cls_name:
        candidates = [["q_proj", "v_proj"], ["q_proj", "k_proj", "v_proj", "out_proj"]]
    elif "dinov2" in cls_name:
        candidates = [["q_proj", "v_proj"], ["query", "value"], ["qkv", "proj"]]
    elif "vit" in cls_name:
        candidates = [["query", "value"], ["q_proj", "v_proj"], ["qkv", "proj"]]
    elif "visiontransformer" in cls_name or hasattr(backbone, "trunk"):
        candidates = [["qkv", "proj"], ["q_proj", "v_proj"], ["query", "value"]]
    else:
        candidates = [
            ["q_proj", "v_proj"],
            ["query", "value"],
            ["qkv", "proj"],
        ]

    for candidate in candidates:
        if set(candidate).issubset(available_linear_leaves):
            return candidate

    # Fallback to any common attention/projection linear leaves present in the model
    common_leaves = ["q_proj", "k_proj", "v_proj", "out_proj", "query", "key", "value", "qkv", "proj"]
    matched = [leaf for leaf in common_leaves if leaf in available_linear_leaves]
    if matched:
        return matched

    raise ValueError(
        f"No matching LoRA target nn.Linear modules found in {type(backbone).__name__}. "
        f"Available linear leaf names: {sorted(available_linear_leaves)}"
    )


def apply_lora_to_backbone(
    backbone: nn.Module,
    r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.1,
    target_modules: list[str] | None = None,
    bias: str = "none",
) -> nn.Module:
    """
    Wraps a pretrained vision backbone with PEFT LoRA adapters.

    Args:
        backbone: Pretrained vision backbone returned by `load_backbone`.
        r: LoRA rank (smaller = fewer trainable parameters; 4-16 is common for ViTs).
        lora_alpha: Scaling factor for LoRA updates (often 1x-2x `r`).
        lora_dropout: Dropout applied to LoRA adapter paths during training.
        target_modules: List of linear submodule names (or regex/substring) to adapt.
            If None, `suggest_lora_target_modules(backbone)` is used.
        bias: Bias training mode passed to `LoraConfig` ("none", "all", or "lora_only").

    Returns:
        A PEFT-wrapped backbone where base weights are frozen and only LoRA
        adapter weights (plus any enabled biases) are trainable.
    """
    resolved_targets = (
        target_modules
        if target_modules is not None
        else suggest_lora_target_modules(backbone)
    )

    lora_config = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias=bias,
        target_modules=resolved_targets,
    )

    peft_backbone = get_peft_model(backbone, lora_config)
    return peft_backbone


def get_trainable_parameters(model: nn.Module) -> list[nn.Parameter]:
    """
    Returns only parameters with `requires_grad=True`.

    Pass this list to your optimizer (e.g., AdamW) so frozen backbone weights
    are never updated or tracked in optimizer momentum states.
    """
    return [param for param in model.parameters() if param.requires_grad]


def print_trainable_summary(model: nn.Module) -> tuple[int, int]:
    """
    Prints trainable vs. total parameter counts and percentage trainable.
    Useful for verifying that LoRA is active before starting a training run.
    """
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    pct = (100.0 * trainable_params / total_params) if total_params > 0 else 0.0
    print(f"Trainable params: {trainable_params:,} / {total_params:,} ({pct:.2f}%)")
    return trainable_params, total_params


class LoRAViTClassifier(nn.Module):
    """
    End-to-end LoRA classifier built on top of `load_backbone` and `encode_features`.

    - Loads the pretrained backbone and `embed_dim` via `load_backbone(model_name)`.
    - Injects LoRA adapters into the backbone via `apply_lora_to_backbone`.
    - Adds a trainable `nn.Linear(embed_dim, num_classes)` head for SIPaKMeD classes.
    """

    def __init__(
        self,
        model_name: str,
        num_classes: int = 5,
        r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.1,
        target_modules: list[str] | None = None,
        bias: str = "none",
    ):
        super().__init__()
        base_backbone, processor_or_preprocess, embed_dim = load_backbone(model_name=model_name)

        # Keep reference to processor/preprocess if caller wants inspection stats later
        self.processor = processor_or_preprocess
        self.embed_dim = embed_dim

        # Wrap backbone with LoRA adapters (base weights frozen inside PEFT wrapper)
        self.backbone = apply_lora_to_backbone(
            backbone=base_backbone,
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
            bias=bias,
        )

        # Trainable classification head mapping (B, embed_dim) -> (B, num_classes)
        self.head = nn.Linear(embed_dim, num_classes)

    def get_embeddings(self, images: torch.Tensor) -> torch.Tensor:
        """Extracts LoRA-adapted feature embeddings of shape (B, embed_dim)."""
        return encode_features(self.backbone, images)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Computes class logits of shape (B, num_classes) from input image tensors."""
        features = self.get_embeddings(images)
        logits = self.head(features)
        return logits
#
#
# ==============================================================================
# 3. OPTIONAL INSPECTION / OPTIMIZER HELPERS
# ==============================================================================

# list_linear_module_names(backbone):
#   Iterate over name, module in backbone.named_modules():
#     If isinstance(module, nn.Linear):
#       collect name
#   Return list of names (helpful for confirming LoRA target_modules per model)

def list_linear_module_names(backbone):
    mod_names = []
    for name, module in backbone.named_modules():
        if isinstance(module, nn.Linear):
            mod_names.append(name)
    return mod_names



