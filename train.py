from unsloth import FastLanguageModel
from datasets import load_dataset
import torch
from transformers import TrainingArguments
from trl import SFTTrainer

# 1. Model aur Tokenizer load karein (4-bit quantized 6GB VRAM ke liye)
max_seq_length = 1024
dtype = None  # Auto detect
load_in_4bit = True

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Qwen2.5-Coder-3B-Instruct-bnb-4bit",
    max_seq_length=max_seq_length,
    dtype=dtype,
    load_in_4bit=load_in_4bit,
)

# 2. LoRA adapters add karein (taake sirf 1-2% weights train hon)
model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    lora_alpha=16,
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=3407,
)

# 3. Dataset format karein
prompt_template = """### Instruction:
{}

### Dataset Summary:
{}

### Response:
{}"""

EOS_TOKEN = tokenizer.eos_token


def formatting_prompts_func(examples):
  instructions = examples["instruction"]
  inputs = examples["input"]
  outputs = examples["output"]
  texts = []
  for instruction, input_text, output in zip(instructions, inputs, outputs):
    text = prompt_template.format(instruction, input_text, output) + EOS_TOKEN
    texts.append(text)
  return {"text": texts}


dataset = load_dataset("json", data_files="dataset.jsonl", split="train")
dataset = dataset.map(formatting_prompts_func, batched=True)

# 4. Trainer setup (GTX 1660 Super ke liye FP16 optimized)
trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    dataset_text_field="text",
    max_seq_length=max_seq_length,
    dataset_num_proc=1,
    packing=False,
    args=TrainingArguments(
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        warmup_steps=5,
        max_steps=60,  # Tez training ke liye (taqreeban 5-10 minute)
        learning_rate=2e-4,
        fp16=True,  # GTX 1660 Super par fp16=True aur bf16=False zaroori hai
        bf16=False,
        logging_steps=5,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="linear",
        seed=3407,
        output_dir="outputs",
    ),
)

print("Training shuru ho rahi hai...")
trainer_stats = trainer.train()

# 5. Trained LoRA model ko save karein
model.save_pretrained("lora_model")
tokenizer.save_pretrained("lora_model")
print("Training complete! Model 'lora_model' folder mein save ho gaya hai.")