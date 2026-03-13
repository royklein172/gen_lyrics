# 🎤 Lyrics Generator – TinyLlama + LoRA

Fine-tune TinyLlama on your favorite lyrics and generate new rap verses in the style of Eminem. Built for a university Generative AI course.

---

## ✨ What does it do?

Train a small language model on rap lyrics using **LoRA** (Low-Rank Adaptation), then prompt it to generate fresh verses. Give it a topic like "last time" or "my life" and get 3 unique snippets back.

---

## 🚀 Quick Start

### 1. Install dependencies

**macOS (Apple Silicon):**
```bash
pip install -r requirements-mac.txt
```

**Google Colab / NVIDIA GPU** (faster with Unsloth):
```bash
pip install -r requirements.txt
```

### 2. Add your lyrics

Edit `lyrics.txt` – one lyric block per paragraph (separated by blank lines). Use the Instruction/Input/Response format. Save as **UTF-8**.

💡 *Tip: If you have few blocks, duplicate the content to increase training tokens.*

### 3. Train

```bash
python train_lyrics.py
```

~30 steps, ~1–2 min on Mac MPS or Colab T4.

### 4. Generate

```bash
python generate.py "last time"
python generate.py "my life"
```

Output is saved to `generated_lyrics.txt`.

### 5. Plot the loss curve (optional)

```bash
python plot_training_loss.py
```

Creates `training_loss.png` for your presentation.

---

## 📁 Project Structure

| File | Description |
|------|-------------|
| `train_lyrics.py` | Loads TinyLlama, applies LoRA, trains with SFTTrainer (30 steps, lr=5e-4) |
| `generate.py` | Eminem-style rap generation with Instruction/Input/Response prompt |
| `plot_training_loss.py` | Generates a loss curve graph for presentations |
| `lyrics.txt` | Training data (rap lyrics in Instruction/Input/Response format) |
| `requirements.txt` | Dependencies for Colab/NVIDIA |
| `requirements-mac.txt` | Dependencies for macOS |

---

## 🔧 Tech Stack

- **Model:** TinyLlama-1.1B-Chat
- **Method:** LoRA fine-tuning (r=16, alpha=16)
- **Framework:** TRL SFTTrainer, PEFT
- **Loss:** Cross-Entropy (NLL)
- **Inference:** Temperature sampling (0.9), Top-K (50), Repetition Penalty (1.5)

---

## 📝 Notes

- **Model not included:** Run `python train_lyrics.py` first to create `lora_model/` before generating.
- On Mac, training uses MPS. For faster training, use [Google Colab](https://colab.research.google.com) with GPU and `requirements.txt`.
