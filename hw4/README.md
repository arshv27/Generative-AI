# HW4: Diffusion Transformer (DiT) with Q-Former for Text-Conditioned Generation

This assignment implements a Diffusion Transformer (DiT) architecture with a Q-Former module for text-to-image generation on CIFAR-10.

## Tasks Completed

### 1. DiT Architecture (`dit.py`)
- Implemented DiT-LLaMA architecture for image generation
- **Timestep Embedder**: Sinusoidal embeddings with MLP
- **Label Embedder**: Class-conditional generation with dropout for CFG
- **Transformer Blocks**: Self-attention with AdaLN (Adaptive Layer Norm) modulation
- **Patchify/Unpatchify**: Convert images to/from patch sequences
- Rotary positional embeddings for spatial awareness

### 2. Q-Former Module (`dit.py` - QueryEmbedder)
- Bridges text embeddings from GPT-2 to DiT conditioning
- Learnable query tokens attend to text features via cross-attention
- Stacked blocks: Self-Attention → Cross-Attention → FFN
- Projects queries to per-layer conditioning for DiT
- Enables text-to-image generation with natural language prompts

### 3. Training Pipeline (`train_qformer.py`)
- Two-stage training: pretrained class-conditional DiT + Q-Former fine-tuning
- Uses GPT-2 hidden states as text features
- Dense caption augmentation for richer text conditioning
- Classifier-Free Guidance (CFG) at inference
- Synonym replacement and caption augmentation for robustness

### 4. Attention Visualization (`attention_visualization.py`)
- Visualize cross-attention maps between text and generated images
- Understand what the model attends to for different prompts

## Architecture
```
Text Prompt → GPT-2 → Q-Former → DiT Conditioning
                                      ↓
              Noise → DiT Transformer → Generated Image
```

## Usage

```bash
# Train Q-Former on CIFAR-10 with dense captions
python train_qformer.py --epochs 20 --cfg 3.0

# Evaluate with custom prompts
python eval_qformer.py --prompt "a red airplane flying in the sky"
```

## Key Concepts Learned
- Diffusion Transformers vs U-Net based diffusion
- Q-Former architecture for vision-language bridging
- AdaLN for conditional generation
- Classifier-Free Guidance for improved sample quality
- Text-conditioned image generation

## Requirements
See `requirements.txt` for dependencies.
