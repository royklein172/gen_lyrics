#!/usr/bin/env python3
"""
Plot training loss curve from trainer_state.json for presentation.
Usage: python plot_training_loss.py
Output: training_loss.png (suitable for slides)
"""

import json
import os

# Try matplotlib, fallback message if not installed
try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use("Agg")  # Non-interactive backend for saving
except ImportError:
    print("matplotlib not found. Install with: pip install matplotlib")
    exit(1)

OUTPUT_IMAGE = "training_loss.png"
MAX_STEPS = 30  # Match TRAIN_STEPS in train_lyrics.py


def find_trainer_state():
    """Find trainer_state.json in lora_model or checkpoint subdirs."""
    candidates = [
        "lora_model/trainer_state.json",
        "lora_model/checkpoint-30/trainer_state.json",
        "lora_model/checkpoint-100/trainer_state.json",
        "lora_model/checkpoint-200/trainer_state.json",
        "lora_model/checkpoint-300/trainer_state.json",
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def main():
    trainer_state_path = find_trainer_state()
    if not trainer_state_path:
        print("Error: trainer_state.json not found in lora_model/")
        print("Run training first (train_lyrics.py) to generate the data.")
        exit(1)

    with open(trainer_state_path, "r", encoding="utf-8") as f:
        state = json.load(f)

    log_history = state.get("log_history", [])
    steps = []
    losses = []
    for entry in log_history:
        if "loss" in entry:
            steps.append(entry["step"])
            losses.append(entry["loss"])

    if not steps:
        print("No loss data found in trainer_state.json")
        exit(1)

    # Create figure with presentation-friendly styling
    plt.figure(figsize=(10, 6))
    plt.plot(steps, losses, color="#2563eb", linewidth=2, label="Cross-Entropy Loss")
    plt.fill_between(steps, losses, alpha=0.2, color="#2563eb")

    plt.xlim(0, MAX_STEPS)
    plt.xlabel("Training Step", fontsize=14)
    plt.ylabel("Loss (Cross-Entropy)", fontsize=14)
    plt.title("Training Loss Curve – TinyLlama LoRA Fine-tuning on Lyrics", fontsize=16)
    plt.grid(True, alpha=0.3)
    plt.legend(loc="upper right", fontsize=12)
    plt.tight_layout()
    plt.savefig(OUTPUT_IMAGE, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Using: {trainer_state_path}")
    print(f"Saved loss curve to {OUTPUT_IMAGE}")
    print(f"  Steps: {steps[0]} → {steps[-1]}")
    print(f"  Loss:  {losses[0]:.3f} → {losses[-1]:.4f}")
    reduction = (1 - losses[-1] / losses[0]) * 100
    print(f"  Reduction: {reduction:.1f}%")


if __name__ == "__main__":
    main()
