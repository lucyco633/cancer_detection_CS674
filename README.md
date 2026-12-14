# <Different Type of Learning with Cytology Image Data>

Testing different methods of learning on medical image data, including linear probing, few-shot classification, and LoRA fine-tuning on vision transformers. The capabities of VLMs and frontier models to classify image data were also tested.

## Setup

Models tested...

ViT Models
 - google/vit-base-patch16-224
 - owkin/phikon-v2
VLMs
 - openai/clip-vit-base-patch16 - CLIP
 - microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224 - BiomedCLIP
Frontier Models
 - TBD (prob chatgpt or claude)

 Methods to be tested...

 - Linear probing: Linear layer attached to pretrained model for classification
 - Few-Shot: Change amounts of labelled data (1%, 5%, 10%)
 - LoRA: Low-Rank Adaptation (Learns small correction matrices to update W instead of updating the whole W matrix)

 Testing Metrics...

 - OOD: Leave out a class, test out of distribution
 - Calibration: Confidence vs accuracy (Use logit probs, average prob for correct classes should match accuracy of test set)
 - Metrics (Use accuracy and F1 to compare all models results (including VLMs))




### Conda Environment
```bash
conda env create -f environment.yml
conda activate vit-env
