# Fine-tuned LLM Domain-Specific dengan Hybrid Training Approach

Fine-tuning Mistral-7B menggunakan LoRA (Low-Rank Adaptation) untuk domain-specific Q&A system.

## Overview

| Component | Details |
|-----------|---------|
| Base Model | Mistral-7B-Instruct-v0.1 |
| Fine-tuning Method | LoRA (Low-Rank Adaptation) |
| Training Data | 52K Alpaca + 300 Synthetic Q&A |
| Domain | Store policies & FAQ (Indonesian) |
| Quantization | 4-bit NF4 |

## Project Structure

```
Fine-tuned-LLM-Domain-Specific-with-Hybrid-Training-Approach/
├── data/                          # Training data
│   ├── alpaca_train.jsonl         # Alpaca dataset (52K)
│   ├── sample_document.txt        # Source document for synthetic data
│   ├── synthetic_qa.jsonl         # Generated Q&A pairs (300)
│   └── combined_train.jsonl       # Combined training data
├── scripts/                       # Data preparation scripts
│   ├── download_dataset.py        # Download Alpaca from HuggingFace
│   ├── generate_synthetic_qa.py   # Generate Q&A using Gemini API
│   └── prepare_dataset.py         # Combine datasets
├── training/                      # Training scripts
│   ├── config.yaml                # Training configuration
│   ├── train.py                   # Main training script
│   └── evaluate.py                # Model evaluation
├── deployment/                    # Deployment
│   └── streamlit_app.py           # Streamlit demo application
├── notebooks/                     # Exploratory analysis
├── results/                       # Training outputs
│   └── fine-tuned-model/          # Saved model weights
├── requirements.txt               # Python dependencies
├── .env                           # API keys (not committed)
├── .gitignore                     # Git ignore rules
├── SETUP.md                       # Setup instructions
└── README.md                      # This file
```

## Quick Start

### 1. Installation

```bash
# Clone repository
git clone <repository-url>
cd Fine-tuned-LLM-Domain-Specific-with-Hybrid-Training-Approach

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure API Keys

Edit `.env` file:
```
GEMINI_API_KEY=your_actual_api_key_here
```

### 3. Prepare Data

```bash
# Download Alpaca dataset
python scripts/download_dataset.py

# Generate synthetic Q&A (requires Gemini API key)
python scripts/generate_synthetic_qa.py --document data/sample_document.txt --num_pairs 300

# Or use manual mode (no API needed)
python scripts/generate_synthetic_qa_manual.py

# Combine datasets
python scripts/prepare_dataset.py
```

### 4. Train Model

```bash
python training/train.py
```

Training takes approximately 2-4 hours depending on hardware.

### 5. Evaluate Model

```bash
# Run evaluation
python training/evaluate.py

# Interactive mode
python training/evaluate.py --interactive
```

### 6. Run Demo

```bash
streamlit run deployment/streamlit_app.py
```

## Training Configuration

Key parameters in `training/config.yaml`:

| Parameter | Value | Description |
|-----------|-------|-------------|
| LoRA r | 8 | Rank of LoRA matrices |
| LoRA alpha | 32 | Scaling factor |
| Target modules | q_proj, v_proj | Layers to apply LoRA |
| Epochs | 3 | Number of training epochs |
| Batch size | 4 | Per-device batch size |
| Learning rate | 0.0005 | Learning rate |
| Max seq length | 512 | Maximum sequence length |

## Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| GPU | 8GB VRAM | 16GB+ VRAM |
| RAM | 16GB | 32GB |
| Storage | 20GB | 50GB |

## Model Performance

The fine-tuned model is optimized for:
- Domain-specific Q&A (store policies, warranty, FAQ)
- Indonesian language support
- Mixed Indonesian-English responses

## License

This project uses the Mistral-7B model which is licensed under Apache 2.0.

## Acknowledgments

- [Mistral AI](https://mistral.ai/) for the base model
- [Hugging Face](https://huggingface.co/) for transformers and datasets
- [Stanford Alpaca](https://github.com/tatsu-lab/stanford_alpaca) for training data
