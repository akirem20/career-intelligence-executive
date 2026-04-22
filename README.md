# Career Intelligence Executive — Phi-3 Fine-Tuned with QLoRA

A domain-specific AI assistant fine-tuned on Microsoft Phi-3-mini-4k-instruct (3.8B)
using QLoRA. Acts as a personal Career Intelligence Executive — aligning ML/AI skills
with top roles at Google DeepMind, Anthropic, NVIDIA, Meta, and Microsoft.

## Structure
#career-intelligence-executive/ ├── src/ │ ├── train.py # BRAIN + TRAIN classes │ └── inference.py # Model loading and generation ├── data/ │ └── data.jsonl # Fine-tuning dataset ├── requirements.txt └── README.md

## How It Works
1. BRAIN loads Phi-3-mini in 4-bit NF4 quantization (QLoRA)
2. TRAIN applies LoRA adapters and runs SFT via TRL SFTTrainer
3. inference.py loads the saved adapter, merges it, and runs generation

## Key Engineering Challenges Solved
- bf16 GradScaler crash: PEFT initializes adapters in bf16 — fixed by switching to bf16=True in SFTConfig
- rope_scaling KeyError: removed trust_remote_code, used native Transformers Phi-3
- Gibberish output: dtype mismatch between training (bf16) and inference (fp16) — matched bfloat16
- Meta device PEFT crash: device_map="auto" splits layers — fixed with device_map={"": "cuda"}
- PEFT config mismatch: adapter saved with PEFT 0.19.1 — fixed with pip install peft --upgrade
- Windows segfault: bitsandbytes unstable on 3GB VRAM — training moved to Kaggle T4

## Training
Run src/train.py on Kaggle T4 GPU. Adapter saved to /kaggle/working/saved_models.

## Inference
Run src/inference.py after training. Requires saved adapter and Kaggle T4 GPU.
