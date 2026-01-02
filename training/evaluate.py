"""
Evaluate fine-tuned model performance
"""

import torch
import yaml
import json
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
import sys

# Fix encoding for Windows
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

def load_config(config_path="training/config.yaml"):
    """Load training configuration"""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def load_model(config):
    """Load fine-tuned model"""
    print("\n[1/3] Loading base model...")
    
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    )
    
    base_model = AutoModelForCausalLM.from_pretrained(
        config["model_name"],
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True
    )
    print("[OK] Base model loaded")
    
    print("\n[2/3] Loading LoRA weights...")
    model = PeftModel.from_pretrained(base_model, config["training"]["output_dir"])
    print("[OK] LoRA weights loaded")
    
    print("\n[3/3] Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(config["model_name"])
    tokenizer.pad_token = tokenizer.eos_token
    print("[OK] Tokenizer loaded")
    
    return model, tokenizer

def generate_response(model, tokenizer, instruction, input_text="", max_length=200):
    """Generate response from model"""
    prompt = f"### Instruction:\n{instruction}\n\n"
    if input_text:
        prompt += f"### Input:\n{input_text}\n\n"
    prompt += "### Response:\n"
    
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_length,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    if "### Response:" in response:
        response = response.split("### Response:")[-1].strip()
    
    return response

def run_evaluation(model, tokenizer):
    """Run evaluation on test questions"""
    
    test_questions = [
        # Domain-specific questions
        {"instruction": "Apa syarat untuk mengembalikan barang di Kampus Store?", "expected_keywords": ["14 hari", "struk", "original"]},
        {"instruction": "Berapa lama garansi untuk produk elektronik?", "expected_keywords": ["1 tahun", "elektronik"]},
        {"instruction": "Apakah bisa COD untuk area Palu?", "expected_keywords": ["500.000", "gratis"]},
        {"instruction": "Bagaimana cara klaim garansi?", "expected_keywords": ["invoice", "KTP", "service center"]},
        {"instruction": "Apa saja metode refund yang tersedia?", "expected_keywords": ["kartu kredit", "e-wallet", "transfer", "cash"]},
        
        # General questions
        {"instruction": "Explain what machine learning is.", "expected_keywords": ["algorithm", "data", "learn"]},
        {"instruction": "What is the capital of France?", "expected_keywords": ["Paris"]},
        {"instruction": "How do you make coffee?", "expected_keywords": ["water", "coffee", "brew"]},
    ]
    
    print("\n" + "=" * 70)
    print(" EVALUATION RESULTS ".center(70))
    print("=" * 70)
    
    results = []
    
    for i, test in enumerate(test_questions, 1):
        print(f"\n--- Question {i}/{len(test_questions)} ---")
        print(f"Q: {test['instruction']}")
        
        response = generate_response(model, tokenizer, test['instruction'])
        print(f"A: {response[:300]}{'...' if len(response) > 300 else ''}")
        
        keywords_found = sum(1 for kw in test['expected_keywords'] if kw.lower() in response.lower())
        keyword_score = keywords_found / len(test['expected_keywords']) * 100
        
        print(f"Score: {keyword_score:.0f}% ({keywords_found}/{len(test['expected_keywords'])} keywords)")
        
        results.append({
            "question": test['instruction'],
            "response": response,
            "keyword_score": keyword_score,
            "keywords_found": keywords_found,
            "total_keywords": len(test['expected_keywords'])
        })
    
    avg_score = sum(r['keyword_score'] for r in results) / len(results)
    
    print("\n" + "=" * 70)
    print(" EVALUATION SUMMARY ".center(70))
    print("=" * 70)
    print(f"\nAverage Keyword Score: {avg_score:.1f}%")
    print(f"Total Questions: {len(results)}")
    print(f"Domain-specific: {len([r for r in results[:5] if r['keyword_score'] >= 50])}/5 passed (>=50%)")
    print(f"General: {len([r for r in results[5:] if r['keyword_score'] >= 50])}/3 passed (>=50%)")
    
    output_file = "results/evaluation_results.json"
    Path("results").mkdir(exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump({
            "average_score": avg_score,
            "total_questions": len(results),
            "results": results
        }, f, indent=2, ensure_ascii=False)
    
    print(f"\nResults saved to: {output_file}")
    print("=" * 70)
    
    return avg_score

def interactive_mode(model, tokenizer):
    """Run interactive Q&A mode"""
    print("\n" + "=" * 70)
    print(" INTERACTIVE MODE ".center(70))
    print("=" * 70)
    print("Type your questions (type 'exit' to quit)")
    print("-" * 70)
    
    while True:
        try:
            question = input("\nYou: ").strip()
            if question.lower() in ['exit', 'quit', 'q']:
                break
            if not question:
                continue
                
            response = generate_response(model, tokenizer, question)
            print(f"\nAssistant: {response}")
            
        except KeyboardInterrupt:
            break
    
    print("\nGoodbye!")

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned model")
    parser.add_argument("--interactive", "-i", action="store_true", help="Run in interactive mode")
    parser.add_argument("--config", default="training/config.yaml", help="Config file path")
    args = parser.parse_args()
    
    print("=" * 70)
    print(" MODEL EVALUATION ".center(70))
    print("=" * 70)
    
    config = load_config(args.config)
    model, tokenizer = load_model(config)
    
    if args.interactive:
        interactive_mode(model, tokenizer)
    else:
        run_evaluation(model, tokenizer)

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n[ERROR] {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
