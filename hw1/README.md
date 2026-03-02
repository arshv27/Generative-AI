# HW1: GPT Implementation with RoPE and Grouped Query Attention

This assignment focuses on implementing key transformer architecture improvements: Rotary Positional Embeddings (RoPE) and Grouped Query Attention (GQA).

## Tasks Completed

### 1. Rotary Positional Embeddings (RoPE)
- Implemented RoPE from the paper "RoFormer: Enhanced Transformer with Rotary Position Embedding"
- Built efficient caching mechanism for sin/cos matrices
- Integrated RoPE into both standard attention and GQA

### 2. Grouped Query Attention (GQA)
- Implemented GQA which allows different numbers of query heads vs key/value heads
- Reduces memory and compute while maintaining model quality
- Supports flexible head ratios (n_query_head must be divisible by n_kv_head)

### 3. Character-Level Language Model
- Trained on Shakespeare text (`input.txt`)
- Uses minGPT architecture with configurable attention mechanisms
- Tracks attention computation time and memory consumption
- Generates text samples during training

## Architecture Details
- **Model**: GPT-mini (6 layers, 6 heads, 192 embedding dim)
- **Dataset**: Character-level Shakespeare corpus
- **Positional Encoding**: Toggle between learned embeddings and RoPE

## Key Files
- `handout/mingpt/model.py` - Core GPT implementation with RoPE and GQA
- `handout/chargpt.py` - Training script for character-level model
- `handout/plotting.py` - Visualization utilities

## Usage

```bash
cd handout

# Train with standard positional embeddings
python chargpt.py --model.rope=False

# Train with RoPE
python chargpt.py --model.rope=True

# Train with GQA (fewer KV heads than query heads)
python chargpt.py --model.n_query_head=6 --model.n_kv_head=2
```

## Key Concepts Learned
- Rotary positional embeddings and their advantages
- Multi-query and grouped-query attention mechanisms
- Memory-efficient attention implementations
- Character-level language modeling
