"""
Combine Alpaca dataset + Synthetic Q&A
Output: data/combined_train.jsonl
"""

import json
from pathlib import Path
import sys

# Fix encoding for Windows
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

def combine_datasets():
    """Combine multiple datasets into one training file"""
    
    print("=" * 60)
    print("COMBINING DATASETS")
    print("=" * 60)
    
    combined = []
    stats = {}
    
    datasets = {
        "Alpaca": "data/alpaca_train.jsonl",
        "Synthetic": "data/synthetic_qa.jsonl"
    }
    
    for name, filepath in datasets.items():
        print(f"\n[Loading] {name} from {filepath}...")
        
        try:
            count = 0
            with open(filepath, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        item = json.loads(line)
                        combined.append(item)
                        count += 1
            
            stats[name] = count
            print(f"[OK] Loaded {count} examples from {name}")
            
        except FileNotFoundError:
            print(f"[WARN] {filepath} not found, skipping...")
            stats[name] = 0
        except Exception as e:
            print(f"[ERROR] Error loading {name}: {e}")
            stats[name] = 0
    
    if not combined:
        print("[ERROR] No data to combine!")
        return False
    
    output_file = "data/combined_train.jsonl"
    print(f"\n[Saving] Writing to {output_file}...")
    
    with open(output_file, "w", encoding="utf-8") as f:
        for item in combined:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    
    print(f"[OK] Saved {len(combined)} examples")
    
    print("\n" + "=" * 60)
    print("COMBINATION COMPLETE!")
    print("=" * 60)
    print("\nDataset Statistics:")
    for name, count in stats.items():
        percentage = (count / len(combined) * 100) if len(combined) > 0 else 0
        print(f"   {name:15s}: {count:6d} examples ({percentage:5.2f}%)")
    print(f"   {'-' * 35}")
    print(f"   {'TOTAL':15s}: {len(combined):6d} examples (100.00%)")
    
    print(f"\nOutput file: {output_file}")
    print(f"File size: {Path(output_file).stat().st_size / 1024 / 1024:.2f} MB")
    print("=" * 60)
    
    return True

if __name__ == "__main__":
    success = combine_datasets()
    sys.exit(0 if success else 1)
