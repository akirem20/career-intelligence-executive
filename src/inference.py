import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

MODEL_ID     = "microsoft/Phi-3-mini-4k-instruct"
ADAPTER_PATH = "/kaggle/working/saved_models"


def load_model(model_id, adapter_path):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
        device_map={"": "cuda"},
    )
    model = PeftModel.from_pretrained(model, adapter_path)
    model = model.merge_and_unload()
    model.eval()
    return model, tokenizer


def ask(model, tokenizer, question):
    prompt = (
        "<|system|>\nYou are Koffi's Career Intelligence Executive.<|end|>\n"
        f"<|user|>\n{question}<|end|>\n"
        "<|assistant|>\n"
    )
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=250,
            do_sample=True,
            temperature=0.7,
            use_cache=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(out[0][inputs['input_ids'].shape[-1]:], skip_special_tokens=True)


if __name__ == "__main__":
    model, tokenizer = load_model(MODEL_ID, ADAPTER_PATH)
    questions = [
        "What is your primary goal as my Career Executive?",
        "How do I align my ML skills with a Google DeepMind role?",
        "Give me motivation for my ML studies today!",
    ]
    for q in questions:
        print(f"\n[USER]: {q}")
        print(f"[EXECUTIVE]: {ask(model, tokenizer, q)}")
