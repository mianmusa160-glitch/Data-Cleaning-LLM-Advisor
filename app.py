import pandas as pd
import streamlit as st
from unsloth import FastLanguageModel

st.set_page_config(page_title="Data Cleaning Advisor", page_icon="🧹", layout="wide")

st.title("🧹 Automated Data Cleaning & Preprocessing Advisor")
st.write("Fine-tuned **Qwen2.5-Coder-3B (v2)** model for diagnosing messy datasets and generating rule-consistent Pandas/Scikit-learn code.")

@st.cache_resource
def load_model():
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name="lora_model_v2",
        max_seq_length=1024,
        dtype=None,
        load_in_4bit=True,
    )
    FastLanguageModel.for_inference(model)
    return model, tokenizer

with st.spinner("Loading fine-tuned v2 model on GPU..."):
    model, tokenizer = load_model()

uploaded_file = st.file_uploader("Upload a messy CSV file (optional)", type=["csv"])
auto_summary = ""

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.subheader("Dataset Preview")
    st.dataframe(df.head())
    lines = [f"Dataset has {len(df):,} rows and {len(df.columns)} columns."]
    for col in df.columns:
        miss_pct = df[col].isna().mean() * 100
        samples = df[col].dropna().unique()[:5].tolist()
        lines.append(
            f"- {col} ({df[col].dtype}): {miss_pct:.1f}% missing, "
            f"{df[col].nunique()} unique, sample values={samples}"
        )
    lines.append(f"- Duplicates: {df.duplicated().sum()} duplicate rows found.")
    auto_summary = "\n".join(lines)

dataset_summary = st.text_area(
    "Dataset Summary (edit or paste manually):",
    value=auto_summary if auto_summary else """Dataset has 1,000 rows and 8 columns.
- patient_id (int64): 0.0% missing, 100 unique, sample values=[1080, 1074, 1067, 1072, 1092]
- patient_name (object): 0.0% missing, 988 unique, sample values=['Tammy Williams', 'Megan Strickland', 'Amanda Schroeder', 'Anthony Mcpherson', 'Benjamin Brown']
- age (int64): 0.0% missing, 73 unique, sample values=[76, 69, 79, 47, 45]
- gender (object): 5.0% missing, 8 unique, sample values=['female', 'F', 'M', 'Male', '0']
- appointment_date (object): 0.0% missing, 735 unique, sample values=['2026/02/26', '05/23/2025', '30-Nov-2025', 'May 18, 25', '2026/03/07']
- department (object): 0.0% missing, 4 unique, sample values=['Cardiology', 'Orthopedics', 'Neurology', 'General']
- billing_amount (object): 5.0% missing, 949 unique, sample values=['£425.8', '€344.26', '€203.34', 'Rs85.76', '$84.44']
- follow_up_required (object): 0.0% missing, 6 unique, sample values=['1', 'Y', 'No', '0', 'Yes']
- Duplicates: 0 duplicate rows found.""",
    height=220
)

if st.button("Analyze & Generate Code", type="primary"):
    instruction = (
        "You are a Data Cleaning & Preprocessing Advisor. Analyze the dataset summary "
        "including sample values, diagnose the actual data quality issues, recommend the "
        "best preprocessing techniques with clear reasons, and provide clean, runnable "
        "Python (pandas/scikit-learn) code that strictly matches your diagnosis."
    )
    prompt = f"""### Instruction:
{instruction}

### Dataset Summary:
{dataset_summary}

### Response:
"""
    with st.spinner("Generating cleaning strategy & code..."):
        inputs = tokenizer([prompt], return_tensors="pt").to("cuda")
        outputs = model.generate(**inputs, max_new_tokens=900, use_cache=True)
        response = tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]
        result = response.split("### Response:")[-1].strip()

    st.markdown("---")
    st.markdown(result)