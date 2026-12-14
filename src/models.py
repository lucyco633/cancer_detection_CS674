from PIL import Image
import requests
import torch.nn as nn
from features import select_feature
import math
import torch


class ViTClassifier(nn.Module):
    def __init__(self, backbone, num_classes, embed_dim,
                 feature_mode='cls', keep_backbone_eval=True):
        super().__init__()
        if feature_mode not in ('cls', 'mean_patch'):
            raise ValueError(f"Invalid feature_mode: {feature_mode}")
        self.backbone = backbone
        self.feature_mode = feature_mode
        self.keep_backbone_eval = keep_backbone_eval
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        tokens = self.backbone(pixel_values=x).last_hidden_state
        feats = select_feature(tokens, self.feature_mode)
        return self.head(feats)

    def train(self, mode=True):
        super().train(mode)
        if self.keep_backbone_eval:
            self.backbone.eval()
        return self


class LoRALinear(nn.Module):
    def __init__(self, base_layer, rank=8, alpha=16, dropout=0.0):
        super().__init__()
        if not isinstance(base_layer, nn.Linear):
            raise TypeError("base_layer must be an nn.Linear")
        if rank <= 0:
            raise ValueError("rank must be positive")

        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad = False

        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / rank
        self.merged = False

        self.lora_down = nn.Linear(base_layer.in_features, rank, bias=False)
        self.lora_up = nn.Linear(rank, base_layer.out_features, bias=False)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # Down: random (Kaiming, as in the LoRA paper's reference code). Up: zeros,
        # so the update starts at zero and the model initially matches the pretrained one.
        nn.init.kaiming_uniform_(self.lora_down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_up.weight)

    def forward(self, x):
        out = self.base_layer(x)
        if self.merged:
            return out
        return out + self.lora_up(self.lora_down(self.dropout(x))) * self.scale


def inject_lora(model, target_names=('query', 'value'), rank=8, alpha=16, dropout=0.0):
    """Replace matching nn.Linear layers with LoRALinear wrappers, in place.

    target_names are matched against the last component of each module's name
    (e.g. 'query' matches 'encoder.layer.0.attention.attention.query').
    Returns the model and the number of layers wrapped.
    """
    # Collect targets first, so we aren't modifying the model while iterating over it.
    targets = [
        name for name, module in model.named_modules()
        if isinstance(module, nn.Linear) and name.split('.')[-1] in target_names
    ]

    if not targets:
        raise ValueError(
            f"No linear layers matched {list(target_names)}. "
            "Check the module names with model.named_modules()."
        )

    for name in targets:
        parent_name, _, child_name = name.rpartition('.')
        parent = model.get_submodule(parent_name) if parent_name else model
        base_layer = getattr(parent, child_name)

        lora_layer = LoRALinear(base_layer, rank=rank, alpha=alpha, dropout=dropout)
        lora_layer.to(base_layer.weight.device)  # keep new matrices on the same device

        setattr(parent, child_name, lora_layer)

    return model, len(targets)


def _lora_modules(model):
    """Return {name: module} for every LoRALinear in the model."""
    return {n: m for n, m in model.named_modules() if isinstance(m, LoRALinear)}


def save_lora_weights(model, path):
    """Save only the LoRA matrices and the classifier head, plus the settings needed to rebuild them."""
    lora_layers = _lora_modules(model)
    if not lora_layers:
        raise ValueError("No LoRALinear layers found. Did you call inject_lora?")

    first = next(iter(lora_layers.values()))
    state = {
        k: v.detach().cpu()
        for k, v in model.state_dict().items()
        if 'lora_' in k or k.startswith('head.')
    }
    torch.save({
        'state': state,
        'rank': first.rank,
        'alpha': first.alpha,
        'wrapped_layers': sorted(lora_layers.keys()),
    }, path)


def load_lora_weights(model, path, map_location='cpu'):
    """Load saved LoRA + head weights into a model that already has LoRA injected with the same settings."""
    ckpt = torch.load(path, map_location=map_location)

    lora_layers = _lora_modules(model)
    if not lora_layers:
        raise ValueError("Model has no LoRALinear layers. Call inject_lora before loading.")

    # Check the structure matches what was saved
    first = next(iter(lora_layers.values()))
    if first.rank != ckpt['rank'] or first.alpha != ckpt['alpha']:
        raise ValueError(
            f"Settings mismatch: model has rank={first.rank}, alpha={first.alpha}; "
            f"checkpoint has rank={ckpt['rank']}, alpha={ckpt['alpha']}."
        )
    if sorted(lora_layers.keys()) != ckpt['wrapped_layers']:
        raise ValueError("The set of LoRA-wrapped layers differs from the checkpoint "
                         "(different target modules or backbone).")

    # Every saved key must exist in the model
    model_keys = set(model.state_dict().keys())
    unexpected = [k for k in ckpt['state'] if k not in model_keys]
    if unexpected:
        raise KeyError(f"Checkpoint keys not found in model: {unexpected[:5]}")

    # strict=False because the state dict is partial (backbone weights aren't saved).
    # Shape mismatches still raise.
    model.load_state_dict(ckpt['state'], strict=False)
    return model


@torch.no_grad()
def merge_lora(model, unwrap=False):
    """Fold each low-rank update into its base weight, for inference.

    unwrap=False: keep the wrappers and set merged=True (reversible with unmerge_lora).
    unwrap=True:  replace wrappers with plain nn.Linear layers (not reversible).
    """
    for name, layer in _lora_modules(model).items():
        if not layer.merged:
            delta = (layer.lora_up.weight @ layer.lora_down.weight) * layer.scale
            layer.base_layer.weight += delta.to(layer.base_layer.weight.dtype)
            layer.merged = True

        if unwrap:
            parent_name, _, child_name = name.rpartition('.')
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, child_name, layer.base_layer)
    return model


@torch.no_grad()
def unmerge_lora(model):
    """Reverse merge_lora (only valid if the wrappers were kept)."""
    for layer in _lora_modules(model).values():
        if layer.merged:
            delta = (layer.lora_up.weight @ layer.lora_down.weight) * layer.scale
            layer.base_layer.weight -= delta.to(layer.base_layer.weight.dtype)
            layer.merged = False
    return model

# def train_linear_probe():
#     backbone, processor = vit_backbone()
#     probe = LinearProbe(backbone, num_classes=5) # num_classes hardcoded as 5 because there are 5 types of cells in the sipakmed dataset

#     for p in probe.backbone.parameters():
#         p.requires_grad = False

#     return None



# processor = ViTImageProcessor.from_pretrained('google/vit-base-patch16-224')
# model = ViTForImageClassification.from_pretrained('google/vit-base-patch16-224')

# inputs = processor(images=image, return_tensors="pt")
# outputs = model(**inputs)
# logits = outputs.logits
# # model predicts one of the 1000 ImageNet classes
# predicted_class_idx = logits.argmax(-1).item()
# print("Predicted class:", model.config.id2label[predicted_class_idx])

