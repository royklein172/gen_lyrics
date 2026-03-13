#!/usr/bin/env python3
"""
Fine-tune TinyLlama on lyrics using LoRA.
- On Colab/NVIDIA: uses Unsloth (faster)
- On macOS: uses standard HuggingFace (Unsloth requires xformers, not supported on Mac)
Usage: python train_lyrics.py
Requires: lyrics.txt in the same directory.
"""

import os
import torch
from datasets import Dataset

# --- Config ---
MODEL_NAME_UNSLOTH = "unsloth/tinyllama-bnb-4bit"
MODEL_NAME_HF = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
LYRICS_FILE = "lyrics.txt"
OUTPUT_DIR = "lora_model"
MAX_SEQ_LENGTH = 512
TRAIN_STEPS = 30
LORA_R = 16
LORA_ALPHA = 16


def load_lyrics_dataset(filepath: str) -> Dataset:
    """Load lyrics from text file and create a dataset with 'text' column."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Lyrics file not found: {filepath}\n"
            "Create lyrics.txt with one lyric block per line (or separated by blank lines)."
        )
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()

    blocks = [b.strip() for b in content.split("\n\n") if b.strip()]
    if not blocks:
        blocks = [line.strip() for line in content.split("\n") if line.strip()]
    if not blocks:
        raise ValueError("lyrics.txt is empty. Add some lyrics to train on.")

    return Dataset.from_dict({"text": blocks})


def train_with_unsloth():
    """Unsloth path - for Colab/NVIDIA GPU."""
    from unsloth import FastLanguageModel
    from trl import SFTConfig, SFTTrainer

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_NAME_UNSLOTH,
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=None,
        load_in_4bit=True,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=LORA_R,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha=LORA_ALPHA,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )
    return model, tokenizer


def train_with_hf():
    """Standard HuggingFace path - for macOS (no Unsloth)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    # Quantization needs CUDA; on Mac use fp16
    if torch.cuda.is_available():
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
        )
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME_HF,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
        model = prepare_model_for_kbit_training(model)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME_HF,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME_HF, trust_remote_code=True)

    model = get_peft_model(
        model,
        LoraConfig(
            r=LORA_R,
            lora_alpha=LORA_ALPHA,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0,
            bias="none",
        ),
    )
    return model, tokenizer


def main():
    dataset = load_lyrics_dataset(LYRICS_FILE)
    print(f"Loaded {len(dataset)} lyric blocks from {LYRICS_FILE}")
    print("Tip: If you have few blocks, duplicate the content in lyrics.txt to increase effective tokens.")

    try:
        print("Using Unsloth (Colab/NVIDIA)...")
        model, tokenizer = train_with_unsloth()
    except ImportError:
        print("Unsloth not available, using standard HuggingFace (macOS)...")
        model, tokenizer = train_with_hf()

    from trl import SFTConfig, SFTTrainer

    use_cuda = torch.cuda.is_available()
    training_args = SFTConfig(
        output_dir=OUTPUT_DIR,
        max_steps=TRAIN_STEPS,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        warmup_steps=5,
        learning_rate=5e-4,
        weight_decay=0.01,
        fp16=use_cuda and not (torch.cuda.is_bf16_supported()),
        bf16=use_cuda and torch.cuda.is_bf16_supported(),
        logging_steps=1,
        save_strategy="steps",
        save_steps=100,
        save_total_limit=2,
        dataset_text_field="text",
        max_length=MAX_SEQ_LENGTH,
        packing=False,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
    )

    print("Starting training...")
    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Saved LoRA weights and tokenizer to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
