# Automated Data Cleaning & Preprocessing Advisor

An LLM-powered web application that diagnoses data quality issues from messy CSV datasets and generates runnable Python (`pandas`/`scikit-learn`) preprocessing code. Built by fine-tuning **Qwen2.5-Coder-3B-Instruct** using **Unsloth (QLoRA)**.

## Key Features
- Upload any messy CSV file via a **Streamlit** UI.
- Automatically extracts column data types, missing value percentages, unique counts, and sample values.
- Diagnoses issues (ID columns, high-cardinality text, mixed currencies, inconsistent categories, mixed date formats, duplicates) and generates rule-consistent cleaning code.

## Model Evolution (v1 vs v2)
- **v1 (350 examples):** Overfit locally on GTX 1660 Super (loss ~0.01), hallucinated currency symbols and incorrectly imputed ID columns.
- **v2 (1,500 examples):** Trained on Google Colab (T4 GPU, 120 steps) with sample values included in prompts and strict preprocessing rules. Accurately detects ID/high-cardinality drops, mixed currencies (`$`, `£`, `€`, `Rs`), and inconsistent binary/categorical labels. *(Known minor limitation: occasional hallucinated column names or binary mapping swaps that require human review.)*

## Tech Stack
- **Model:** Qwen2.5-Coder-3B-Instruct (4-bit QLoRA via Unsloth)
- **Framework:** PyTorch, Transformers, TRL, PEFT, Accelerate
- **UI:** Streamlit
- **Data Processing:** Pandas, NumPy, Scikit-learn

## How to Run Locally
```bash
git clone <your-repo-url>
cd DataCleaning_LLM
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py

## Output Screenshots

### Model v1 (Before Retraining — Overfit & Rule Errors)
![Model v1 Output](Screenshots/lora_v1_Output.png.png)

### Model v2 (After Retraining — Generated Python Code)
![Model v2 Output](Screenshots/lora_v2_Output.png.png)