"""
Download Alpaca dataset dari HuggingFace
Output: data/alpaca_train.jsonl (52K examples)
"""

import json
from pathlib import Path
from datasets import load_dataset
import sys
import os

# Fix encoding for Windows
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

def download_alpaca():
    """Download dan save Alpaca dataset"""
    
    print("=" * 60)
    print("DOWNLOADING ALPACA DATASET")
    print("=" * 60)
    
    try:
        # Load dataset dari HuggingFace
        print("\n[1/4] Loading dataset dari HuggingFace...")
        dataset = load_dataset("tatsu-lab/alpaca", split="train")
        print(f"[OK] Loaded {len(dataset)} examples")
        
        # Create data directory
        print("\n[2/4] Creating data directory...")
        Path("data").mkdir(exist_ok=True)
        print("[OK] Directory created")
        
        # Convert dan save to JSONL
        print("\n[3/4] Converting to JSONL format...")
        output_file = "data/alpaca_train.jsonl"
        
        with open(output_file, "w", encoding="utf-8") as f:
            for i, item in enumerate(dataset):
                data_point = {
                    "instruction": item["instruction"],
                    "input": item["input"],
                    "output": item["output"]
                }
                f.write(json.dumps(data_point, ensure_ascii=False) + "\n")
                
                if (i + 1) % 5000 == 0:
                    print(f"   Processed {i + 1}/{len(dataset)} examples...")
        
        print(f"[OK] Converted {len(dataset)} examples")
        
        # Verify output
        print("\n[4/4] Verifying output file...")
        with open(output_file, "r", encoding="utf-8") as f:
            first_line = f.readline()
            test_item = json.loads(first_line)
            assert "instruction" in test_item
            assert "input" in test_item
            assert "output" in test_item
        print("[OK] Verification passed")
        
        # Summary
        print("\n" + "=" * 60)
        print("DOWNLOAD COMPLETE!")
        print("=" * 60)
        print(f"Output file: {output_file}")
        print(f"Total examples: {len(dataset)}")
        print(f"File size: {Path(output_file).stat().st_size / 1024 / 1024:.2f} MB")
        print("=" * 60)
        
        return True
        
    except Exception as e:
        print(f"\n[ERROR] {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = download_alpaca()
    sys.exit(0 if success else 1)
