# HW3: GPT-2 Fine-tuning with LoRA

This assignment implements Low-Rank Adaptation (LoRA) for efficient fine-tuning of large language models, specifically GPT-2.

## Tasks Completed

### 1. LoRA Implementation (`lora.py`)
- Built `LoRALinear` class extending `nn.Linear` with low-rank adapters
- Implemented weight initialization following the original paper:
  - Matrix A: Kaiming uniform initialization
  - Matrix B: Zero initialization
- Added **weight merging/demerging** for efficient inference
- Implemented `mark_only_lora_as_trainable()` to freeze base model weights

### 2. GPT-2 Integration (`model.py`)
- Modified GPT-2 attention layers to use `LoRALinear`
- Applied LoRA to both `c_attn` (Q, K, V projections) and `c_proj` (output projection)
- Supports loading pretrained GPT-2 weights with LoRA adapters
- Configurable LoRA rank, alpha (scaling), and dropout

### 3. Training Pipeline (`train.py`)
- Fine-tuning GPT-2 on custom datasets
- Only trains LoRA parameters (small fraction of total)
- Supports warmup scheduling and gradient clipping

### 4. Text Generation (`generate.py`)
- Generate text with fine-tuned LoRA model
- Temperature and top-k sampling support

## LoRA Details
- **Rank**: Determines the expressiveness of adaptation (typical: 4-64)
- **Alpha**: Scaling factor for LoRA weights
- **Dropout**: Applied to LoRA path during training
- **Weight Merging**: In eval mode, LoRA weights are merged into base weights for efficient inference

## Usage

```bash
# Train with LoRA
python train.py --lora_rank 8 --lora_alpha 16

# Generate text
python generate.py --prompt "Once upon a time"
```

## Key Concepts Learned
- Parameter-efficient fine-tuning (PEFT)
- Low-rank matrix factorization for adaptation
- Selective parameter training
- Weight merging for inference efficiency

## Requirements
See `requirements.txt` for dependencies.
