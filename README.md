# Generative AI Course Projects - CMU

A collection of projects completed as part of the [Generative AI course (10-423/623/723)](https://www.cs.cmu.edu/~mgormley/courses/10423-f25/) at Carnegie Mellon University. These assignments cover fundamental to advanced concepts in generative models and transformer architectures.

> **⚠️ Academic Integrity Notice for CMU Students**
> 
> If you are currently enrolled in or plan to take this course, **do not reference this repository** to complete your assignments. Per the course policy: *"It is explicitly forbidden to use any such sources, or to consult people who have solved these problems before."* Violations carry severe penalties including negative scores and potential dismissal. Complete your work independently and collaborate only as permitted by course guidelines.

## Projects Overview

| Assignment | Topic | Description |
|------------|-------|-------------|
| [HW0](./hw0/) | **Deep Learning Fundamentals** | Image and text classification with PyTorch - building custom datasets, CNNs, and LSTMs |
| [HW1](./hw1/) | **Transformer Architectures** | GPT implementation with Rotary Positional Embeddings (RoPE) and Grouped Query Attention (GQA) |
| [HW2](./hw2/) | **Diffusion Models** | DDPM (Denoising Diffusion Probabilistic Models) from scratch with U-Net architecture |
| [HW3](./hw3/) | **Efficient Fine-tuning** | LoRA (Low-Rank Adaptation) implementation for parameter-efficient GPT-2 fine-tuning |
| [HW4](./hw4/) | **Vision-Language Models** | DiT (Diffusion Transformer) with Q-Former for text-conditioned image generation |

## Key Topics Covered

- **Deep Learning Basics**: Custom datasets, training loops, experiment tracking with wandb
- **Attention Mechanisms**: Multi-head attention, RoPE, Grouped Query Attention
- **Diffusion Models**: Forward/reverse diffusion, noise scheduling, U-Net and DiT architectures
- **Parameter-Efficient Training**: LoRA adapters, selective fine-tuning
- **Vision-Language**: Q-Former, cross-attention, classifier-free guidance

## Tech Stack

- PyTorch
- Transformers (HuggingFace)
- Weights & Biases (wandb)
- einops

## Structure

```
genAI/
├── hw0/          # Image & Text Classification
├── hw1/          # GPT with RoPE & GQA
├── hw2/          # DDPM Diffusion
├── hw3/          # GPT-2 with LoRA
├── hw4/          # DiT with Q-Former
└── README.md
```

Each homework directory contains its own README with detailed implementation notes and usage instructions.

## License

Educational project - CMU Generative AI Course
