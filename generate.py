#!/usr/bin/env python3
"""
Generate lyric snippets using the fine-tuned TinyLlama + LoRA.
Uses structured prompt: Instruction / Input / Response.
Usage: python generate.py [input]
Example: python generate.py "last time"
"""

import os
import sys
import torch

# --- Config ---
LORA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lora_model")
OUTPUT_FILE = "generated_lyrics.txt"
DEFAULT_INPUT = "last time"
NUM_SNIPPETS = 3
MAX_NEW_TOKENS = 128
TEMPERATURE = 0.9
TOP_K = 50
REPETITION_PENALTY = 1.5
DO_SAMPLE = True

PROMPT_TEMPLATE = """### Instruction: Write a rap song in the style of Eminem.

### Input: {input_text}

### Response:"""


def load_with_unsloth():
    from unsloth import FastLanguageModel
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=LORA_PATH,
        max_seq_length=512,
        dtype=None,
        load_in_4bit=True,
    )
    return FastLanguageModel.for_inference(model), tokenizer


def load_with_hf():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel, PeftConfig

    # Load from local folder only (no HF lookup)
    tokenizer = AutoTokenizer.from_pretrained(
        LORA_PATH, trust_remote_code=True, local_files_only=True
    )
    # Load base model from adapter config or use TinyLlama
    try:
        config = PeftConfig.from_pretrained(LORA_PATH, local_files_only=True)
        base = config.base_model_name_or_path
    except Exception:
        base = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    model = AutoModelForCausalLM.from_pretrained(
        base,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(model, LORA_PATH)
    return model, tokenizer


def main():
    user_input = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_INPUT
    prompt = PROMPT_TEMPLATE.format(input_text=user_input)

    if not os.path.isdir(LORA_PATH):
        print(f"Error: {LORA_PATH} not found. Run training first: python train_lyrics.py")
        sys.exit(1)

    print("Loading fine-tuned model (base + LoRA)...")
    try:
        model, tokenizer = load_with_unsloth()
    except ImportError:
        model, tokenizer = load_with_hf()

    print(f"\nGenerating {NUM_SNIPPETS} lyric snippets for input: \"{user_input}\"\n")
    print("-" * 50)

    lines = [f"Input: {user_input}\n", "=" * 50 + "\n"]
    for i in range(NUM_SNIPPETS):
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE,
            top_k=TOP_K,
            repetition_penalty=REPETITION_PENALTY,
            do_sample=DO_SAMPLE,
            pad_token_id=tokenizer.eos_token_id,
        )
        text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        if prompt in text:
            text = text.split("### Response:")[-1].strip()
        elif text.startswith(user_input):
            text = text[len(user_input):].strip()
        snippet = f"[Snippet {i + 1}]\n{text}\n"
        print(snippet)
        print("-" * 50)
        lines.append(snippet + "-" * 50 + "\n")

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), OUTPUT_FILE)
    with open(out_path, "w", encoding="utf-8") as f:
        f.writelines(lines)
    print(f"\nSaved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
