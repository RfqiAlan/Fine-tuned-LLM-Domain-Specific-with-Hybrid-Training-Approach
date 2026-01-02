"""
Generate synthetic Q&A pairs dari dokumen menggunakan Gemini API
Output: data/synthetic_qa.jsonl
"""

import json
import argparse
import os
import sys
from pathlib import Path
import google.generativeai as genai
from dotenv import load_dotenv
import time

# Fix encoding for Windows
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# Load environment variables
load_dotenv()

def configure_gemini():
    """Setup Gemini API"""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "your_gemini_api_key_here":
        raise ValueError("GEMINI_API_KEY tidak ditemukan atau belum diset di .env file!")
    
    genai.configure(api_key=api_key)
    print("[OK] Gemini API configured")

def generate_qa_pairs(document_text, num_pairs=100, batch_size=20):
    """Generate Q&A pairs dari dokumen"""
    
    print(f"\n[GENERATION] Generating {num_pairs} Q&A pairs...")
    print(f"[GENERATION] Batch size: {batch_size} pairs per call")
    
    all_qa_pairs = []
    num_batches = (num_pairs + batch_size - 1) // batch_size
    
    model = genai.GenerativeModel("gemini-pro")
    
    for batch_num in range(num_batches):
        current_batch_size = min(batch_size, num_pairs - len(all_qa_pairs))
        
        print(f"\n--- Batch {batch_num + 1}/{num_batches} ({current_batch_size} pairs) ---")
        
        prompt = f"""Based on the following document, generate {current_batch_size} realistic question-answer pairs.

DOCUMENT:
{document_text}

REQUIREMENTS:
1. Questions should be natural and varied (what, how, when, why, can, etc.)
2. Answers should be accurate and based solely on document content
3. Mix of simple and complex questions
4. Some questions in Indonesian, some in English
5. Output ONLY valid JSON array, no markdown, no explanation

OUTPUT FORMAT (JSON only):
[
  {{"instruction": "Question here?", "input": "", "output": "Detailed answer here."}},
  {{"instruction": "Another question?", "input": "", "output": "Another answer."}}
]

Generate {current_batch_size} pairs now:"""

        try:
            response = model.generate_content(prompt)
            json_str = response.text.strip()
            
            # Handle markdown code blocks
            if "```json" in json_str:
                json_str = json_str.split("```json")[1].split("```")[0].strip()
            elif "```" in json_str:
                parts = json_str.split("```")
                if len(parts) >= 2:
                    json_str = parts[1].strip()
            
            batch_pairs = json.loads(json_str)
            
            if not isinstance(batch_pairs, list):
                print(f"[WARN] Expected list, got {type(batch_pairs)}")
                continue
            
            valid_pairs = []
            for item in batch_pairs:
                if isinstance(item, dict) and "instruction" in item and "output" in item:
                    if "input" not in item:
                        item["input"] = ""
                    valid_pairs.append(item)
            
            all_qa_pairs.extend(valid_pairs)
            print(f"[OK] Generated {len(valid_pairs)} valid pairs (Total: {len(all_qa_pairs)})")
            
            if batch_num < num_batches - 1:
                time.sleep(2)
                
        except json.JSONDecodeError as e:
            print(f"[ERROR] JSON parsing error: {e}")
            print(f"Response text preview: {response.text[:200] if response.text else 'Empty'}")
        except Exception as e:
            print(f"[ERROR] Error in batch {batch_num + 1}: {e}")
            time.sleep(5)
    
    return all_qa_pairs[:num_pairs]

def main():
    parser = argparse.ArgumentParser(description="Generate synthetic Q&A pairs using LLM")
    parser.add_argument("--document", required=True, help="Path to source document")
    parser.add_argument("--num_pairs", type=int, default=100, help="Number of Q&A pairs to generate")
    parser.add_argument("--llm", default="gemini", choices=["gemini", "anthropic", "openai"], help="LLM to use")
    parser.add_argument("--output", default="data/synthetic_qa.jsonl", help="Output file path")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("SYNTHETIC DATA GENERATION")
    print("=" * 60)
    
    print("\n[1/5] Configuring API...")
    configure_gemini()
    
    print(f"\n[2/5] Reading document: {args.document}")
    try:
        with open(args.document, "r", encoding="utf-8") as f:
            document_text = f.read()
        print(f"[OK] Document loaded ({len(document_text)} characters)")
    except FileNotFoundError:
        print(f"[ERROR] File not found: {args.document}")
        sys.exit(1)
    
    print(f"\n[3/5] Generating {args.num_pairs} Q&A pairs...")
    qa_pairs = generate_qa_pairs(document_text, args.num_pairs)
    
    if not qa_pairs:
        print("[ERROR] No Q&A pairs generated!")
        sys.exit(1)
    
    print("\n[4/5] Preparing output...")
    Path(args.output).parent.mkdir(exist_ok=True, parents=True)
    
    print(f"\n[5/5] Saving to {args.output}")
    with open(args.output, "w", encoding="utf-8") as f:
        for item in qa_pairs:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    
    print("\n" + "=" * 60)
    print("GENERATION COMPLETE!")
    print("=" * 60)
    print(f"Output file: {args.output}")
    print(f"Total Q&A pairs: {len(qa_pairs)}")
    print(f"File size: {Path(args.output).stat().st_size / 1024:.2f} KB")
    
    print("\n--- Sample Q&A Pairs ---")
    for i, item in enumerate(qa_pairs[:3], 1):
        print(f"\n{i}. Q: {item['instruction']}")
        print(f"   A: {item['output'][:100]}...")
    
    print("\n" + "=" * 60)

if __name__ == "__main__":
    main()
