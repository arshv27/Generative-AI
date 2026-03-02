# HW2: Denoising Diffusion Probabilistic Models (DDPM)

This assignment implements DDPM from scratch, covering the complete diffusion process including forward noising and reverse denoising.

## Tasks Completed

### 1. Diffusion Process (`diffusion.py`)
- Implemented **cosine noise schedule** for smoother training
- Built **forward diffusion** (`q_sample`): Adding noise to images at arbitrary timesteps
- Built **reverse diffusion** (`p_sample`): Denoising step using predicted noise
- Implemented **sampling loop** (`p_sample_loop`): Full generation from pure noise
- Computed **training loss** (`p_losses`): L1 loss between predicted and actual noise

### 2. U-Net Architecture (`unet.py`)
- Time embedding with sinusoidal positional encoding
- Encoder-decoder structure with skip connections
- Group normalization and attention blocks
- Residual connections throughout

### 3. Training Pipeline (`trainer.py`)
- EMA (Exponential Moving Average) for stable model weights
- Periodic image sampling during training
- Checkpoint saving and loading

## Key Equations Implemented
- Forward process: `x_t = sqrt(α̅_t) * x_0 + sqrt(1 - α̅_t) * ε`
- Reverse process: Predict `x_0` from `x_t` and compute posterior mean
- Loss: `L = ||ε - ε_θ(x_t, t)||₁`

## Usage

```bash
# Train the diffusion model
python main.py

# Or run in Colab/Kaggle
# See run_in_colab.ipynb or run_in_kaggle.ipynb
```

## Results
Generated samples are saved in the `results/` directory during training.

## Key Concepts Learned
- Diffusion probabilistic models theory
- Noise scheduling strategies
- U-Net architecture for image generation
- EMA for training stability

## Requirements
See `requirements.txt` for dependencies.
