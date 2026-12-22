from unsloth import FastLanguageModel

# 1. Trained LoRA model load karein
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="lora_model",
    max_seq_length=1024,
    dtype=None,
    load_in_4bit=True,
)
FastLanguageModel.for_inference(model)  # 2x tez inference ke liye

# 2. Test dataset summary
instruction = "You are a Data Cleaning & Preprocessing Advisor. Analyze the dataset summary, diagnose the data quality issues, recommend the best preprocessing techniques with reasons, and provide clean Python (pandas/scikit-learn) code."

sample_input = """Dataset has 3,000 rows and 4 columns.
- Income (float64): 22% missing values, right-skewed distribution
- Joining_Date (object): Mixed date formats like '2023-05-01' and '01/05/2023'
- City (object): 4 categories, 0% missing
- Duplicates: 15 duplicate rows found."""

prompt_template = """### Instruction:
{}

### Dataset Summary:
{}

### Response:
"""

prompt = prompt_template.format(instruction, sample_input)
inputs = tokenizer([prompt], return_tensors="pt").to("cuda")

# 3. Output generate karein
outputs = model.generate(**inputs, max_new_tokens=300, use_cache=True)
response = tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]

print("\n=== MODEL RESPONSE ===")
print(response.split("### Response:")[-1].strip())