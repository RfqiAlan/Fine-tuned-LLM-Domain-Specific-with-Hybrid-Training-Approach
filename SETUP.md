# Setup Instructions

## Prerequisites
- Python 3.9 or higher
- CUDA-compatible GPU (recommended: 8GB+ VRAM)
- Git

## Installation Steps

### 1. Clone Repository
```bash
git clone <repository-url>
cd Fine-tuned-LLM-Domain-Specific-with-Hybrid-Training-Approach
```

### 2. Create Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure API Keys
Edit the `.env` file and add your API keys:
```
GEMINI_API_KEY=your_actual_gemini_api_key
```

Get your Gemini API key from: https://makersuite.google.com/app/apikey

### 5. Verify Installation
```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import transformers; print(f'Transformers: {transformers.__version__}')"
python -c "import peft; print(f'PEFT: {peft.__version__}')"
python -c "print(f'CUDA Available: {torch.cuda.is_available()}')"
```

## Quick Start

### Step 1: Download Alpaca Dataset
```bash
python scripts/download_dataset.py
```

### Step 2: Generate Synthetic Data
```bash
# With Gemini API
python scripts/generate_synthetic_qa.py --document data/sample_document.txt --num_pairs 300

# Without API (manual mode)
python scripts/generate_synthetic_qa_manual.py
```

### Step 3: Combine Datasets
```bash
python scripts/prepare_dataset.py
```

### Step 4: Start Training
```bash
python training/train.py
```

### Step 5: Run Demo
```bash
streamlit run deployment/streamlit_app.py
```

## Troubleshooting

### CUDA Out of Memory
- Reduce `per_device_train_batch_size` in `training/config.yaml`
- Increase `gradient_accumulation_steps` to compensate

### bitsandbytes Installation Issues (Windows)
```bash
pip install bitsandbytes-windows
```

### Slow Training
- Ensure CUDA is properly installed
- Check GPU utilization with `nvidia-smi`
