from transformers import AutoConfig, AutoModel, AutoImageProcessor, CLIPVisionModel


def load_backbone(model_name='google/vit-base-patch16-224'):
    config = AutoConfig.from_pretrained(model_name)
    processor = AutoImageProcessor.from_pretrained(model_name)

    if config.model_type == 'clip':
        model = CLIPVisionModel.from_pretrained(model_name)
        embed_dim = model.config.hidden_size
    else:
        model = AutoModel.from_pretrained(model_name)
        embed_dim = model.config.hidden_size

    return model, processor, embed_dim
