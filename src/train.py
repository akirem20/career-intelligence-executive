import os
import gc
import torch
import datasets
from peft import LoraConfig, get_peft_model
from transformers import BitsAndBytesConfig, AutoTokenizer, AutoModelForCausalLM
from trl import SFTConfig, SFTTrainer

os.environ["PYTHONUTF8"] = "1"


class BRAIN:
    def __init__(self, model_id):
        self.model_id = model_id
        self.bit_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type='nf4',
            bnb_4bit_use_double_quant=True,
        )

    def get_model_and_tokenizer(self):
        tokenizer = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=True)
        tokenizer.padding_side = 'right'
        tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            quantization_config=self.bit_config,
            trust_remote_code=True,
            device_map="auto",
            rope_scaling=None,
        )
        return model, tokenizer


class TRAIN:
    @staticmethod
    def format_prompt(example):
        messages = example['messages']
        text = (
            f"<|system|>\n{messages[0]['content']}<|end|>\n"
            f"<|user|>\n{messages[1]['content']}<|end|>\n"
            f"<|assistant|>\n{messages[2]['content']}<|end|>"
        )
        return {'text': text}

    def run(self, model, tokenizer, data_file):
        lora_config = LoraConfig(
            target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_up_proj', 'down_proj'],
            task_type='CAUSAL_LM',
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
        )
        model = get_peft_model(model, lora_config)
        model.enable_input_require_grads()
        model.config.use_cache = False

        dataset = datasets.load_dataset('json', data_files=data_file, split='train')
        dataset = dataset.map(self.format_prompt)

        trainer = SFTTrainer(
            model=model,
            train_dataset=dataset,
            processing_class=tokenizer,
            args=SFTConfig(
                output_dir='/kaggle/working/saved_models',
                learning_rate=2e-4,
                max_steps=100,
                max_length=512,
                dataset_text_field='text',
                fp16=False,
                bf16=True,
                gradient_checkpointing=True,
                optim="paged_adamw_32bit",
                report_to="none",
                save_strategy="no",
            ),
        )
        torch.cuda.empty_cache()
        gc.collect()
        trainer.train()
        trainer.save_model('/kaggle/working/saved_models')
        return model


if __name__ == "__main__":
    DATA_PATH = "/kaggle/input/data-ai-model/data.jsonl"
    MODEL_ID  = "microsoft/Phi-3-mini-4k-instruct"
    model, tokenizer = BRAIN(MODEL_ID).get_model_and_tokenizer()
    TRAIN().run(model, tokenizer, DATA_PATH)
