md("## Deployment & Ringkasan")

md(f"- Artifacts in `{OUTDIR}`: {os.listdir(OUTDIR)}")

zip_path = "/content/results.zip"
!zip -r -q {zip_path} {OUTDIR}
md(f"All results zipped to `{zip_path}`. You can download via Files panel or:")
print("Download command (uncomment to auto-download):")
print("from google.colab import files; files.download('/content/results.zip')")

#--

import pandas as pd
from IPython.display import display

file_path = "/content/cirrhosis.csv"
df = pd.read_csv(file_path)

print("Shape:", df.shape)
display(df.head(10))

print("\nData types & non-null counts:")
display(df.info())   # ringkasan
print("\nMissing values per column:")
print(df.isnull().sum().sort_values(ascending=False).head(20))

#--

df2 = df.copy()

if 'Age' in df2.columns:
    age_num = pd.to_numeric(df2['Age'], errors='coerce')
    total = len(age_num)
    serial_count = (age_num > 1000).sum()  
    print(f"Age numeric valid: {age_num.notna().sum()}/{total}, serial-like (>1000): {serial_count}")

    if serial_count / max(1, total) >= 0.2:
        dob = pd.to_datetime(age_num, unit='D', origin='1899-12-30', errors='coerce')
        reference_year = 2000
        df2['DOB'] = dob
        df2['Age_clean'] = df2['DOB'].dt.year.apply(lambda y: reference_year - y if pd.notna(y) else pd.NA)
        print("Detected Excel-serial -> created 'Age_clean' from DOB (reference year 2000).")
        display(df2[['Age','DOB','Age_clean']].head(8))
    else:
        df2['Age_clean'] = age_num
        print("Treated 'Age' as numeric age (no Excel-serial conversion).")
        display(df2['Age_clean'].describe())
else:
    print("Kolom 'Age' tidak ditemukan; melewatkan konversi.")


#--

import matplotlib.pyplot as plt

missing = df2.isnull().sum().sort_values(ascending=False)
plt.figure(figsize=(8,3))
plt.bar(missing.index.astype(str)[:10], missing.values[:10])
plt.xticks(rotation=45, ha='right')
plt.title("Missing values (top 10 cols)")
plt.tight_layout(); plt.show()

if 'Status' in df2.columns:
    plt.figure(figsize=(5,3))
    s = df2['Status'].value_counts(dropna=False)
    plt.bar(s.index.astype(str), s.values)
    plt.title("Distribusi kelas: Status")
    plt.tight_layout(); plt.show()

plt.figure(figsize=(10,3))
plt.subplot(1,2,1)
if 'Age_clean' in df2.columns and df2['Age_clean'].notna().sum()>0:
    plt.hist(pd.to_numeric(df2['Age_clean'], errors='coerce').dropna(), bins=12)
    plt.title("Histogram: Age_clean")
else:
    plt.text(0.5,0.5,"No Age_clean", ha='center', va='center'); plt.axis('off')

plt.subplot(1,2,2)
if 'Bilirubin' in df2.columns:
    vals = pd.to_numeric(df2['Bilirubin'], errors='coerce').dropna()
    plt.boxplot(vals, vert=True)
    plt.title("Boxplot: Bilirubin")
else:
    plt.text(0.5,0.5,"No Bilirubin", ha='center', va='center'); plt.axis('off')

plt.tight_layout(); plt.show()

#--

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import numpy as np

def make_ohe():
    try:
        return OneHotEncoder(handle_unknown='ignore', sparse=False)
    except TypeError:
        return OneHotEncoder(handle_unknown='ignore', sparse_output=False)

data = df2.copy()
if 'ID' in data.columns: data = data.drop(columns=['ID'])
target_col = 'Status' if 'Status' in data.columns else None
X = data.drop(columns=[target_col]) if target_col else data.copy()
y = data[target_col] if target_col else None

if 'Age_clean' in X.columns and 'Age' in X.columns:
    X = X.drop(columns=['Age'])

numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = X.select_dtypes(include=['object','category']).columns.tolist()

print("Numeric cols:", numeric_cols)
print("Categorical cols:", categorical_cols)

num_pipe = Pipeline([('imputer', SimpleImputer(strategy='median')),
                     ('scaler', StandardScaler())])
cat_pipe = Pipeline([('imputer', SimpleImputer(strategy='most_frequent')),
                     ('onehot', make_ohe())])

preprocessor = ColumnTransformer([('num', num_pipe, numeric_cols),
                                  ('cat', cat_pipe, categorical_cols)])

X_arr = preprocessor.fit_transform(X)

try:
    fnames = preprocessor.get_feature_names_out()
    fnames = [f.replace('num__','').replace('cat__','') for f in fnames]
except Exception:
    num_names = numeric_cols
    ohe = preprocessor.named_transformers_['cat']['onehot']
    cat_names = []
    for i, col in enumerate(categorical_cols):
        cats = ohe.categories_[i]
        cat_names += [f"{col}__{c}" for c in cats]
    fnames = num_names + cat_names

import pandas as pd
X_processed = pd.DataFrame(X_arr, columns=fnames)

if y is not None:
    le = LabelEncoder()
    y_enc = le.fit_transform(y.fillna('NA'))
    print("Target mapping:", dict(zip(le.classes_, le.transform(le.classes_))))
else:
    y_enc = None

print("Processed shape:", X_processed.shape)
display(X_processed.head(6))


#--

from sklearn.model_selection import train_test_split

df_out = X_processed.copy()
if y_enc is not None:
    df_out['Status_enc'] = y_enc

out_path = "/content/preprocessed_cirrhosis.csv"
df_out.to_csv(out_path, index=False)
print("Saved preprocessed CSV to:", out_path)

if y_enc is not None:
    X_train, X_test, y_train, y_test = train_test_split(
        X_processed, y_enc, test_size=0.2, random_state=42, stratify=y_enc
    )
    print("Train shape:", X_train.shape, "Test shape:", X_test.shape)
    print("Class counts (original):", pd.Series(y_enc).value_counts().to_dict())
else:
    print("No target column found; only features saved.")
