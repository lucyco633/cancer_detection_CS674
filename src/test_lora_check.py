"""Sanity checks for ViTClassifier + LoRA functions.

Uses a tiny randomly initialized ViT so it runs in seconds with no downloads.
Adjust the import line below to match where your models.py lives
(e.g. `from src.models import ...`).
"""
import os
import tempfile

import torch
import torch.nn as nn
from transformers import ViTConfig, ViTModel

from models import (
    ViTClassifier, LoRALinear, inject_lora,
    save_lora_weights, load_lora_weights, merge_lora, unmerge_lora,
)

# ---- tiny test setup -------------------------------------------------------
HIDDEN, LAYERS, HEADS = 64, 2, 4
RANK, ALPHA, NUM_CLASSES = 4, 8, 5
TARGETS = ('q_proj', 'v_proj')


def make_backbone(seed=0):
    torch.manual_seed(seed)
    cfg = ViTConfig(hidden_size=HIDDEN, num_hidden_layers=LAYERS,
                    num_attention_heads=HEADS, intermediate_size=128,
                    image_size=32, patch_size=16)
    return ViTModel(cfg, add_pooling_layer=False).eval()


def make_lora_model(seed=0):
    backbone = make_backbone(seed)
    backbone, n = inject_lora(backbone, TARGETS, rank=RANK, alpha=ALPHA, dropout=0.0)
    model = ViTClassifier(backbone, NUM_CLASSES, HIDDEN, keep_backbone_eval=False)
    return model, n


def freeze_except_lora_and_head(model):
    for name, p in model.named_parameters():
        p.requires_grad = ('lora_' in name) or name.startswith('head.')


def perturb_lora(model, std=0.1):
    """Simulate training: make lora_up nonzero so the update actually does something."""
    torch.manual_seed(123)
    for m in model.modules():
        if isinstance(m, LoRALinear):
            nn.init.normal_(m.lora_up.weight, std=std)


def check(name, condition, detail=""):
    print(f"[{'PASS' if condition else 'FAIL'}] {name} {detail}")
    if not condition:
        raise AssertionError(name)


X = torch.randn(2, 3, 32, 32)


# ---- 1. injection leaves outputs unchanged (lora_up is zero) ---------------
def test_injection_identity():
    backbone = make_backbone()
    with torch.no_grad():
        before = backbone(pixel_values=X).last_hidden_state
    backbone, n = inject_lora(backbone, TARGETS, rank=RANK, alpha=ALPHA)
    with torch.no_grad():
        after = backbone(pixel_values=X).last_hidden_state
    check("injection: layers wrapped", n == LAYERS * len(TARGETS),
          f"(got {n}, expected {LAYERS * len(TARGETS)})")
    check("injection: output unchanged", torch.allclose(before, after, atol=1e-6))


# ---- 2. trainable parameter count ------------------------------------------
def test_param_counts():
    model, n = make_lora_model()
    freeze_except_lora_and_head(model)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    expected = n * RANK * (HIDDEN + HIDDEN) + (HIDDEN * NUM_CLASSES + NUM_CLASSES)
    check("params: trainable count", trainable == expected,
          f"(got {trainable}, expected {expected}; {100 * trainable / total:.2f}% of {total})")


# ---- 3. gradients flow only where they should ------------------------------
# def test_gradients():
#     model, _ = make_lora_model()
#     freeze_except_lora_and_head(model)
#     model.train()
#     model(X).sum().backward()
#     layer = model.backbone.encoder.layer[0].attention.q_proj
#     check("grads: lora_up has nonzero grad", layer.lora_up.weight.grad.abs().sum() > 0)
#     check("grads: base layer has no grad", layer.base_layer.weight.grad is None)
#     check("grads: head has grad", model.head.weight.grad is not None)
def test_gradients():
    model, _ = make_lora_model()
    freeze_except_lora_and_head(model)
    model.train()
    model(X).sum().backward()
    layer = model.backbone.layers[0].attention.q_proj
    check("grads: lora_up has nonzero grad", layer.lora_up.weight.grad.abs().sum() > 0)
    check("grads: base layer has no grad", layer.base_layer.weight.grad is None)
    check("grads: head has grad", model.head.weight.grad is not None)


# ---- 4. train-mode behavior of the keep_backbone_eval flag -----------------
def test_train_modes():
    probe = ViTClassifier(make_backbone(), NUM_CLASSES, HIDDEN, keep_backbone_eval=True)
    probe.train()
    check("modes: probe backbone stays in eval", probe.backbone.training is False)
    lora_model, _ = make_lora_model()
    lora_model.train()
    check("modes: LoRA backbone is in train", lora_model.backbone.training is True)


# ---- 5. save / load round trip ---------------------------------------------
def test_save_load():
    model, _ = make_lora_model()
    perturb_lora(model)
    model.eval()
    with torch.no_grad():
        out_a = model(X)

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "lora.pt")
        save_lora_weights(model, path)

        fresh, _ = make_lora_model()          # same base weights (same seed), zero LoRA
        fresh.eval()
        with torch.no_grad():
            check("save/load: fresh model differs before loading",
                  not torch.allclose(out_a, fresh(X), atol=1e-4))
        load_lora_weights(fresh, path)
        with torch.no_grad():
            out_b = fresh(X)
        check("save/load: outputs match after loading", torch.allclose(out_a, out_b, atol=1e-6))

        # mismatched settings should be rejected
        bad = ViTClassifier(inject_lora(make_backbone(), TARGETS, rank=RANK * 2, alpha=ALPHA)[0],
                            NUM_CLASSES, HIDDEN, keep_backbone_eval=False)
        try:
            load_lora_weights(bad, path)
            check("save/load: rank mismatch is rejected", False)
        except ValueError:
            check("save/load: rank mismatch is rejected", True)


# ---- 6. merge / unmerge / unwrap -------------------------------------------
def test_merge():
    model, _ = make_lora_model()
    perturb_lora(model)
    model.eval()
    with torch.no_grad():
        original = model(X)

    merge_lora(model)
    with torch.no_grad():
        merged = model(X)
    check("merge: output matches unmerged", torch.allclose(original, merged, atol=1e-4))

    unmerge_lora(model)
    with torch.no_grad():
        restored = model(X)
    check("merge: unmerge restores output", torch.allclose(original, restored, atol=1e-4))

    merge_lora(model, unwrap=True)
    n_left = sum(isinstance(m, LoRALinear) for m in model.modules())
    with torch.no_grad():
        unwrapped = model(X)
    check("merge: unwrap removes all wrappers", n_left == 0)
    check("merge: unwrapped output matches", torch.allclose(original, unwrapped, atol=1e-4))


if __name__ == "__main__":
    for t in (test_injection_identity, test_param_counts, test_gradients,
              test_train_modes, test_save_load, test_merge):
        print(f"\n--- {t.__name__} ---")
        t()
    print("\nAll checks passed.")