import json
import random

random.seed(42)

INSTRUCTION = (
    "You are a Data Cleaning & Preprocessing Advisor. Analyze the dataset summary "
    "including sample values, diagnose the actual data quality issues, recommend the "
    "best preprocessing techniques with clear reasons, and provide clean, runnable "
    "Python (pandas/scikit-learn) code that strictly matches your diagnosis."
)

DOMAINS = [
    ("patient_id", "patient_name", "doctor", "department", "billing_amount"),
    ("order_id", "customer_name", "sales_rep", "region", "order_total"),
    ("employee_id", "employee_name", "manager", "branch", "salary"),
    ("transaction_id", "account_holder", "merchant", "category", "amount"),
    ("student_id", "student_name", "instructor", "program", "tuition_fee"),
    ("booking_id", "guest_name", "agent", "city", "price"),
]

CURRENCIES = [
    (["$120.50", "€99.0", "£425.8", "Rs85.76", "$452.37"], "mixed currency symbols ('$', '€', '£', 'Rs')"),
    (["$1,200.50", "$2,500.00", "$1,800", "$950.25", "$3,100"], "'$' symbol and commas"),
    (["Rs1,500", "Rs2,300.5", "Rs980", "Rs4,200", "Rs1,100"], "'Rs' prefix and commas"),
    (["£55.20", "£120.00", "£89.99", "£210.50", "£45.00"], "'£' currency symbol"),
]

DATE_COLS = [
    ("appointment_date", ["2026/02/26", "05/23/2025", "30-Nov-2025", "May 18, 25", "2025-09-01"]),
    ("booking_date", ["2024/12/03", "12-Jun-2024", "August 05, 24", "09/09/2024", "2024-08-17"]),
    ("order_date", ["2025/01/15", "15-01-2025", "Jan 20, 25", "02/14/2025", "2025-03-10"]),
    ("joining_date", ["2023-05-01", "01/05/2023", "May 01, 23", "01-May-2023", "2023/05/01"]),
]

GENDER_VARIANTS = [
    (["Male", "female", "M", "F", "0", "1", "male", "Female"], "inconsistent labels ('Male', 'male', 'M', '1', 'Female', 'female', 'F', '0')"),
    (["M", "F", "m", "f", "Male", "Female"], "mixed case and shorthand ('M'/'m'/'Male', 'F'/'f'/'Female')"),
]

BOOL_COLS = [
    ("follow_up_required", ["0", "1", "Y", "N", "Yes", "No"]),
    ("is_active", ["Yes", "No", "Y", "N", "1", "0"]),
    ("is_returned", ["true", "false", "1", "0", "Y", "N"]),
    ("churn", ["Yes", "No", "yes", "no", "1", "0"]),
]

DEPT_POOLS = {
    "department": ["Cardiology", "Orthopedics", "Neurology", "General"],
    "region": ["North", "South", "East", "West"],
    "branch": ["Lahore", "Faisalabad", "Karachi", "Islamabad"],
    "category": ["Electronics", "Clothing", "Grocery", "Furniture"],
    "program": ["BS-AI", "BS-CS", "BS-SE", "BS-DS"],
    "city": ["London", "New York", "Dubai", "Toronto"],
}

def make_example(idx):
    id_col, name_col, rep_col, cat_col, amt_col = random.choice(DOMAINS)
    rows = random.choice([1000, 1500, 2500, 5000, 8000])
    dups = random.choice([0, 0, 12, 25, 40])
    age_miss = random.choice([0.0, 4.5, 10.0, 18.2])
    amt_miss = random.choice([5.0, 8.5, 12.0, 20.0])
    gender_miss = random.choice([0.0, 5.0, 7.5])

    curr_samples, curr_desc = random.choice(CURRENCIES)
    date_col, date_samples = random.choice(DATE_COLS)
    gender_samples, gender_desc = random.choice(GENDER_VARIANTS)
    bool_col, bool_samples = random.choice(BOOL_COLS)
    cat_vals = DEPT_POOLS[cat_col]

    # Build Input Summary (matches app.py format with sample values!)
    summary_lines = [
        f"Dataset has {rows:,} rows and 8 columns.",
        f"- {id_col} (int64): 0.0% missing, {rows // 10} unique, sample values=[1080, 1074, 1067, 1072, 1092]",
        f"- {name_col} (object): 0.0% missing, {int(rows * 0.98)} unique, sample values=['Ali Khan', 'Sara Ahmed', 'John Doe', 'Amna Tariq', 'Usman Raza']",
        f"- age (float64): {age_miss:.1f}% missing, 70 unique, sample values=[24, 69, 47, 35, 52]",
        f"- gender (object): {gender_miss:.1f}% missing, {len(gender_samples)} unique, sample values={gender_samples[:5]}",
        f"- {date_col} (object): 0.0% missing, {int(rows * 0.7)} unique, sample values={date_samples[:5]}",
        f"- {cat_col} (object): 0.0% missing, {len(cat_vals)} unique, sample values={cat_vals}",
        f"- {amt_col} (object): {amt_miss:.1f}% missing, {int(rows * 0.9)} unique, sample values={curr_samples[:5]}",
        f"- {bool_col} (object): 0.0% missing, {len(bool_samples)} unique, sample values={bool_samples[:5]}",
        f"- Duplicates: {dups} duplicate rows found.",
    ]
    dataset_summary = "\n".join(summary_lines)

    # Build Ground-Truth Diagnosis & Matching Python Code
    diag = []
    code = [
        "import pandas as pd",
        "import numpy as np",
        "",
    ]

    if dups > 0:
        diag.append(f"- **Duplicates**: {dups} duplicate rows found -> drop using `drop_duplicates()` to prevent bias/data leakage.")
        code.append(f"# 1. Remove {dups} duplicate rows")
        code.append("df = df.drop_duplicates().reset_index(drop=True)\n")
    else:
        diag.append("- **Duplicates**: 0 duplicate rows found -> no action needed.")

    diag.append(f"- **`{id_col}`**: Identifier column with 0.0% missing -> do NOT impute or scale; drop before ML modeling.")
    diag.append(f"- **`{name_col}`**: High-cardinality text column ({int(rows * 0.98)} unique values) -> do NOT apply One-Hot Encoding (causes dimensionality explosion); drop before modeling.")
    code.append(f"# 2. Drop ID and high-cardinality text columns before modeling")
    code.append(f"df_model = df.drop(columns=['{id_col}', '{name_col}'])\n")

    if age_miss > 0:
        diag.append(f"- **`age`**: Numerical column with {age_miss:.1f}% missing -> impute missing values with **median** (robust to outliers).")
        code.append("# 3. Impute missing age with median")
        code.append("df_model['age'] = df_model['age'].fillna(df_model['age'].median())\n")
    else:
        diag.append("- **`age`**: Numerical column with 0.0% missing -> no imputation needed.")

    diag.append(f"- **`gender`**: Contains {gender_desc} -> standardize to `'Male'` / `'Female'` first.")
    code.append("# 4. Standardize gender values")
    code.append("gender_map = {'m': 'Male', 'male': 'Male', '1': 'Male', 'f': 'Female', 'female': 'Female', '0': 'Female'}")
    code.append("df_model['gender'] = df_model['gender'].astype(str).str.strip().str.lower().map(gender_map)")
    if gender_miss > 0:
        diag.append(f"- **`gender` missing**: {gender_miss:.1f}% missing -> impute with **mode** (most frequent value) after standardization.")
        code.append("df_model['gender'] = df_model['gender'].fillna(df_model['gender'].mode()[0])\n")
    else:
        code.append("")

    diag.append(f"- **`{date_col}`**: Stored as `object` with mixed date formats -> parse with `pd.to_datetime(format='mixed', errors='coerce')`.")
    code.append(f"# 5. Parse mixed date formats in {date_col}")
    code.append(f"df_model['{date_col}'] = pd.to_datetime(df_model['{date_col}'], format='mixed', errors='coerce')\n")

    diag.append(f"- **`{amt_col}`**: Stored as `object` due to {curr_desc} and {amt_miss:.1f}% missing -> strip non-numeric characters using regex, convert to numeric, then impute missing values with **median**.")
    code.append(f"# 6. Clean currency symbols and impute {amt_col} with median")
    code.append(f"df_model['{amt_col}'] = df_model['{amt_col}'].astype(str).str.replace(r'[^\\d.]', '', regex=True)")
    code.append(f"df_model['{amt_col}'] = pd.to_numeric(df_model['{amt_col}'], errors='coerce')")
    code.append(f"df_model['{amt_col}'] = df_model['{amt_col}'].fillna(df_model['{amt_col}'].median())\n")

    diag.append(f"- **`{bool_col}`**: Inconsistent binary labels ({bool_samples}) -> map to consistent `1` / `0`.")
    code.append(f"# 7. Standardize binary column {bool_col}")
    code.append("bool_map = {'yes': 1, 'y': 1, 'true': 1, '1': 1, 'no': 0, 'n': 0, 'false': 0, '0': 0}")
    code.append(f"df_model['{bool_col}'] = df_model['{bool_col}'].astype(str).str.strip().str.lower().map(bool_map)\n")

    diag.append(f"- **`{cat_col}`**: Low-cardinality nominal category ({len(cat_vals)} unique values) -> safe for **One-Hot Encoding** (`pd.get_dummies`).")
    code.append(f"# 8. One-hot encode low-cardinality category {cat_col} and gender")
    code.append(f"df_model = pd.get_dummies(df_model, columns=['{cat_col}', 'gender'], drop_first=True)")

    response = "### Diagnosis & Recommendations\n" + "\n".join(diag) + "\n\n### Python Code\n```python\n" + "\n".join(code) + "\n```"

    return {
        "instruction": INSTRUCTION,
        "input": dataset_summary,
        "output": response,
    }

def main():
    examples = [make_example(i) for i in range(1500)]
    with open("dataset_v2.jsonl", "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")
    print(f"Successfully generated {len(examples)} examples in dataset_v2.jsonl")

if __name__ == "__main__":
    main()