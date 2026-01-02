"""
Fine-tune Mistral-7B dengan LoRA
"""

import torch
import yaml
import json
from pathlib import Path
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    BitsAndBytesConfig,
)
from peft import get_peft_model, LoraConfig, TaskType, prepare_model_for_kbit_training
from trl import SFTTrainer
import sys
import os

# Fix encoding for Windows
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

def load_config(config_path="training/config.yaml"):
    """Load training configuration"""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def load_dataset_from_jsonl(filepath):
    """Load dataset dari JSONL file"""
    data = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return Dataset.from_list(data)

def format_instruction(example):
    """Format data untuk instruction tuning"""
    text = f"### Instruction:\n{example['instruction']}\n\n"
    if example.get('input'):
        text += f"### Input:\n{example['input']}\n\n"
    text += f"### Response:\n{example['output']}"
    return {"text": text}

def main():
    print("=" * 70)
    print(" FINE-TUNING MISTRAL-7B WITH LORA ".center(70))
    print("=" * 70)
    
    # Check CUDA availability
    print(f"\n[0/10] Checking hardware...")
    if torch.cuda.is_available():
        print(f"[OK] CUDA available: {torch.cuda.get_device_name(0)}")
        print(f"     GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    else:
        print("[WARN] CUDA not available, training will be slow on CPU")
    
    # Load config
    print("\n[1/10] Loading configuration...")
    config = load_config()
    print(f"[OK] Config loaded: {config['model_name']}")
    
    # Setup quantization
    print("\n[2/10] Setting up 4-bit quantization...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    )
    print("[OK] Quantization configured (4-bit NF4)")
    
    # Load model
    print(f"\n[3/10] Loading model: {config['model_name']}...")
    print("       This may take a few minutes...")
    model = AutoModelForCausalLM.from_pretrained(
        config["model_name"],
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True
    )
    model = prepare_model_for_kbit_training(model)
    print("[OK] Model loaded with 4-bit quantization")
    
    # Load tokenizer
    print("\n[4/10] Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(config["model_name"])
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    print("[OK] Tokenizer loaded")
    
    # Setup LoRA
    print("\n[5/10] Configuring LoRA...")
    lora_config = LoraConfig(
        r=config["lora"]["r"],
        lora_alpha=config["lora"]["lora_alpha"],
        target_modules=config["lora"]["target_modules"],
        lora_dropout=config["lora"]["lora_dropout"],
        bias=config["lora"]["bias"],
        task_type=TaskType.CAUSAL_LM
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    print("[OK] LoRA configured")
    
    # Load training data
    print(f"\n[6/10] Loading training data: {config['data']['dataset_path']}...")
    dataset = load_dataset_from_jsonl(config["data"]["dataset_path"])
    dataset = dataset.map(format_instruction, remove_columns=dataset.column_names)
    print(f"[OK] Loaded {len(dataset)} training examples")
    
    # Create output directory
    print("\n[7/10] Creating output directory...")
    Path(config["training"]["output_dir"]).mkdir(parents=True, exist_ok=True)
    print(f"[OK] Output dir: {config['training']['output_dir']}")
    
    # Setup training arguments
    print("\n[8/10] Configuring training arguments...")
    training_args = TrainingArguments(
        output_dir=config["training"]["output_dir"],
        num_train_epochs=config["training"]["num_train_epochs"],
        per_device_train_batch_size=config["training"]["per_device_train_batch_size"],
        gradient_accumulation_steps=config["training"]["gradient_accumulation_steps"],
        learning_rate=config["training"]["learning_rate"],
        warmup_steps=config["training"]["warmup_steps"],
        weight_decay=config["training"]["weight_decay"],
        logging_steps=config["training"]["logging_steps"],
        save_steps=config["training"]["save_steps"],
        save_total_limit=config["training"]["save_total_limit"],
        fp16=config["training"].get("fp16", True),
        report_to="none",
        optim="paged_adamw_32bit",
        lr_scheduler_type="cosine",
        gradient_checkpointing=True,
    )
    print("[OK] Training arguments configured")
    
    # Create trainer
    print("\n[9/10] Creating SFT Trainer...")
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        peft_config=lora_config,
        dataset_text_field="text",
        max_seq_length=config["data"]["max_seq_length"],
        tokenizer=tokenizer,
        args=training_args,
        packing=True,
    )
    print("[OK] Trainer created")
    
    # Start training
    print("\n[10/10] Starting training...")
    print("=" * 70)
    print(" TRAINING IN PROGRESS ".center(70))
    print("=" * 70)
    print(f"\nEstimated time: 2-4 hours (depends on hardware)")
    print(f"Dataset size: {len(dataset)} examples")
    print(f"Epochs: {config['training']['num_train_epochs']}")
    print(f"Effective batch size: {config['training']['per_device_train_batch_size'] * config['training']['gradient_accumulation_steps']}")
    print("-" * 70)
    
    trainer.train()
    
    print("\n[OK] Training completed!")
    
    # Save model
    print("\n[SAVING] Saving fine-tuned model...")
    trainer.save_model(config["training"]["output_dir"])
    tokenizer.save_pretrained(config["training"]["output_dir"])
    
    # Save training metadata
    metadata = {
        "model": config["model_name"],
        "lora_r": config["lora"]["r"],
        "lora_alpha": config["lora"]["lora_alpha"],
        "target_modules": config["lora"]["target_modules"],
        "num_examples": len(dataset),
        "num_epochs": config["training"]["num_train_epochs"],
        "batch_size": config["training"]["per_device_train_batch_size"],
        "learning_rate": config["training"]["learning_rate"],
        "max_seq_length": config["data"]["max_seq_length"]
    }
    
    with open(f"{config['training']['output_dir']}/training_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    
    print(f"[OK] Model saved to: {config['training']['output_dir']}")
    
    print("\n" + "=" * 70)
    print(" TRAINING COMPLETE! ".center(70))
    print("=" * 70)
    print(f"\nModel location: {config['training']['output_dir']}")
    print(f"Training examples: {len(dataset)}")
    print(f"LoRA rank: {config['lora']['r']}")
    print(f"LoRA alpha: {config['lora']['lora_alpha']}")
    print("\nNext steps:")
    print("  1. Run evaluation: python training/evaluate.py")
    print("  2. Run demo: streamlit run deployment/streamlit_app.py")
    print("=" * 70)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n[WARN] Training interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n[ERROR] TRAINING FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
