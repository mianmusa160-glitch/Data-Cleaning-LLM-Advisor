import json
import random

# Mukhtalif real-world messy dataset scenarios
scenarios = [
    {
        "summary": "Dataset has 1,000 rows and 4 columns.\n- Age (float64): 18% missing values, right-skewed (mean=35, median=29)\n- Salary (float64): 2% missing, extreme outliers detected (IQR method)\n- Department (object): 5 unique categories, 0% missing\n- Purchased (int64): Binary target (0/1)",
        "diagnosis": "1. **Age**: 18% missing with a right-skewed distribution -> use Median imputation (mean would be distorted by skew).\n2. **Salary**: Few missing values + extreme outliers -> impute with Median and scale with RobustScaler.\n3. **Department**: Nominal categorical feature (5 categories) -> apply One-Hot Encoding.",
        "code": """import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Impute numeric columns with median
num_cols = ['Age', 'Salary']
cat_cols = ['Department']

preprocessor = ColumnTransformer([
    ('num', Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', RobustScaler())
    ]), num_cols),
    ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
])

df_clean = preprocessor.fit_transform(df)"""
    },
    {
        "summary": "Dataset has 2,500 rows.\n- Date (object): Strings like '2024/01/15' and '15-01-2024'\n- Price (object): Contains '$' symbol and commas like '$1,200.50'\n- Duplicates: 47 exact duplicate rows found.",
        "diagnosis": "1. **Duplicates**: Drop 47 duplicate rows to prevent data leakage/bias.\n2. **Price**: Wrong data type (`object`) due to currency symbols -> strip `$` and `,`, then convert to float.\n3. **Date**: Mixed string formats -> parse using `pd.to_datetime(errors='coerce')`.",
        "code": """import pandas as pd

# 1. Remove duplicate rows
df = df.drop_duplicates().reset_index(drop=True)

# 2. Clean Price column and convert to float
df['Price'] = df['Price'].str.replace('$', '', regex=False).str.replace(',', '', regex=False).astype(float)

# 3. Standardize Date column
df['Date'] = pd.to_datetime(df['Date'], format='mixed', errors='coerce')"""
    },
    {
        "summary": "Dataset has 5,000 rows.\n- Height_cm (float64): Normal distribution, 3% missing\n- Weight_kg (float64): Normal distribution, 1% missing\n- Education (object): Ordered values ['High School', 'Bachelor', 'Master', 'PhD']",
        "diagnosis": "1. **Height_cm & Weight_kg**: Normally distributed with low missingness -> use Mean imputation and StandardScaler.\n2. **Education**: Ordinal categorical variable -> use OrdinalEncoder with explicit order.",
        "code": """import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

num_cols = ['Height_cm', 'Weight_kg']
ord_cols = ['Education']
edu_order = [['High School', 'Bachelor', 'Master', 'PhD']]

preprocessor = ColumnTransformer([
    ('num', Pipeline([
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler())
    ]), num_cols),
    ('ord', OrdinalEncoder(categories=edu_order), ord_cols)
])

df_clean = preprocessor.fit_transform(df)"""
    }
]

instruction = "You are a Data Cleaning & Preprocessing Advisor. Analyze the dataset summary, diagnose the data quality issues, recommend the best preprocessing techniques with reasons, and provide clean Python (pandas/scikit-learn) code."

# Slight variations generate kar ke 350 examples banana
dataset = []
noise_notes = [
    "",
    "\nNote: Preparing data for a Logistic Regression model.",
    "\nNote: Preparing data for a Linear Regression / SVM model.",
    "\nGoal: Build a clean scikit-learn preprocessing pipeline.",
    "\nTask: Suggest cleaning steps and runnable Python code."
]

for i in range(350):
    base = random.choice(scenarios)
    note = random.choice(noise_notes)
    entry = {
        "instruction": instruction,
        "input": base["summary"] + note,
        "output": f"### Diagnosis & Recommendations\n{base['diagnosis']}\n\n### Python Code\n```python\n{base['code']}\n```"
    }
    dataset.append(entry)

with open("dataset.jsonl", "w", encoding="utf-8") as f:
    for item in dataset:
        f.write(json.dumps(item) + "\n")

print("dataset.jsonl successfully created with", len(dataset), "examples!")