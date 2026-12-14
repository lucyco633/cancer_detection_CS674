"""End-to-end smoke test using a real pretrained ViT checkpoint and image input.

Run from the project root with:
    PYTHONPATH=src python src/e2e_check.py
"""
from io import BytesIO
import os
import tempfile

from PIL import Image
import requests
import torch
import torch.nn as nn
from transformers import ViTImageProcessor, ViTModel

from models import (
    ViTClassifier,
    LoRALinear,
    inject_lora,
    save_lora_weights,
    load_lora_weights,
    merge_lora,
    unmerge_lora,
)


MODEL_NAME = "google/vit-base-patch16-224"
SAMPLE_IMAGE_URL = "https://images.unsplash.com/photo-1518791841217-8f162f1e1131?w=512"
NUM_CLASSES = 4
RANK = 8
ALPHA = 16
DROPOUT = 0.1
TARGETS = ("q_proj", "v_proj")


def load_sample_image() -> Image.Image:
    """Fetch a sample RGB image, falling back to a synthetic image if offline."""
    try:
        resp = requests.get(SAMPLE_IMAGE_URL, timeout=10)
        resp.raise_for_status()
        return Image.open(BytesIO(resp.content)).convert("RGB")
    except Exception as exc:
        print(f"[INFO] Falling back to synthetic image ({exc})")
        img = Image.new("RGB", (224, 224), color=(120, 160, 200))
        return img


def check(name: str, condition: bool, detail: str = "") -> None:
    print(f"[{'PASS' if condition else 'FAIL'}] {name} {detail}")
    if not condition:
        raise AssertionError(name)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Running on device: {device}")

    # 1. Load pretrained backbone + processor + real image
    processor = ViTImageProcessor.from_pretrained(MODEL_NAME)
    backbone = ViTModel.from_pretrained(MODEL_NAME, add_pooling_layer=False)
    image = load_sample_image()
    batch = processor(images=[image, image], return_tensors="pt")
    pixel_values = batch["pixel_values"].to(device)
    targets = torch.tensor([0, 1], dtype=torch.long, device=device)

    # 2. Inject LoRA with non-zero dropout and wrap in ViTClassifier
    backbone, n_wrapped = inject_lora(
        backbone, target_names=TARGETS, rank=RANK, alpha=ALPHA, dropout=DROPOUT
    )
    check("e2e: LoRA layers injected", n_wrapped > 0, f"(wrapped={n_wrapped})")

    model = ViTClassifier(
        backbone=backbone,
        num_classes=NUM_CLASSES,
        embed_dim=backbone.config.hidden_size,
        feature_mode="mean_patch",
        keep_backbone_eval=False,
    ).to(device)

    # Freeze everything except LoRA weights and classifier head
    for name, param in model.named_parameters():
        param.requires_grad = ("lora_" in name) or name.startswith("head.")

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    check("e2e: trainable params present", len(trainable_params) > 0)

    # 3. Single real training step
    optimizer = torch.optim.AdamW(trainable_params, lr=1e-4)
    criterion = nn.CrossEntropyLoss()

    model.train()
    logits_before = model(pixel_values)
    loss_before = criterion(logits_before, targets)
    optimizer.zero_grad()
    loss_before.backward()
    optimizer.step()

    check("e2e: finite initial loss", torch.isfinite(loss_before).item(), f"(loss={loss_before.item():.4f})")

    # 4. Eval mode + merge/unmerge check with dropout > 0
    model.eval()
    with torch.no_grad():
        eval_logits = model(pixel_values)
        merge_lora(model)
        merged_logits = model(pixel_values)
        unmerge_lora(model)
        unmerged_logits = model(pixel_values)

    check("e2e: merge matches eval output", torch.allclose(eval_logits, merged_logits, atol=1e-4))
    check("e2e: unmerge restores eval output", torch.allclose(eval_logits, unmerged_logits, atol=1e-4))

    # 5. Save and reload LoRA weights into a fresh pretrained model
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = os.path.join(tmpdir, "e2e_lora.pt")
        save_lora_weights(model, ckpt_path)

        fresh_backbone = ViTModel.from_pretrained(MODEL_NAME, add_pooling_layer=False)
        fresh_backbone, _ = inject_lora(
            fresh_backbone, target_names=TARGETS, rank=RANK, alpha=ALPHA, dropout=DROPOUT
        )
        fresh_model = ViTClassifier(
            backbone=fresh_backbone,
            num_classes=NUM_CLASSES,
            embed_dim=fresh_backbone.config.hidden_size,
            feature_mode="mean_patch",
            keep_backbone_eval=False,
        ).to(device)

        load_lora_weights(fresh_model, ckpt_path, map_location=device)
        fresh_model.eval()
        with torch.no_grad():
            reloaded_logits = fresh_model(pixel_values)

        check(
            "e2e: reloaded checkpoint matches logits",
            torch.allclose(eval_logits, reloaded_logits, atol=1e-5),
        )

    print("\nEnd-to-end check passed.")


if __name__ == "__main__":
    main()