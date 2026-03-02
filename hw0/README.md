# HW0: Introduction to Deep Learning with PyTorch

This assignment covers foundational deep learning concepts including image classification and text classification using PyTorch.

## Tasks Completed

### 1. Image Classification (`img_classifier.py`)
- Built a custom dataset loader for CSV-based image data
- Implemented two model architectures:
  - **Simple MLP**: Flattens images and uses fully connected layers
  - **CNN**: Convolutional neural network with LayerNorm and GELU activation
- Trained classifiers to distinguish between **parrot**, **narwhal**, and **axolotl** images
- Integrated Weights & Biases (wandb) for experiment tracking
- Implemented image logging and visualization during evaluation

### 2. Text Classification (`txt_classifier.py`)
- Built a custom tokenizer and vocabulary from scratch
- Implemented padding and truncation for variable-length sequences
- Created two model architectures:
  - **EmbeddingBag Model**: Uses PyTorch's EmbeddingBag for efficient text classification
  - **LSTM Model**: Bidirectional LSTM with adaptive max pooling
- Implemented learning rate scheduling based on validation performance

## Key Concepts Learned
- PyTorch Dataset and DataLoader patterns
- Custom transforms and data preprocessing
- Training loops with proper evaluation
- Experiment tracking with wandb

## Usage

```bash
# Image classification
python img_classifier.py --model cnn --n_epochs 10 --use_wandb

# Text classification  
python txt_classifier.py --model lstm --epochs 5 --optimizer adam
```

## Requirements
See `requirements.txt` for dependencies.
