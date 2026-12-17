import pandas as pd
import re
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import classification_report

df = pd.read_csv("re_dataset.csv", encoding="latin-1")

label_cols = [
    "HS_Race",
    "HS_Religion",
    "HS_Gender",
    "HS_Physical",
    "HS_Group",
    "HS_Individual"
]

df = df[["Tweet"] + label_cols].dropna()

df["HS_binary"] = df[label_cols].max(axis=1)

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["clean"] = df["Tweet"].apply(clean_text)

X = df["clean"]
y = df["HS_binary"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

binary_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=3,
        max_df=0.9,
        sublinear_tf=True
    )),
    ("clf", LinearSVC(class_weight="balanced"))
])

binary_pipeline.fit(X_train, y_train)
y_pred = binary_pipeline.predict(X_test)

print("\n===============================")
print(" BINARY CLASSIFICATION (SVM)")
print("===============================")
print(classification_report(y_test, y_pred))

with open("hs_binary_model.pkl", "wb") as f:
    pickle.dump(binary_pipeline, f)

df_hate = df[df["HS_binary"] == 1]

X_multi = df_hate["clean"]
y_multi = df_hate[label_cols]

multi_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=3,
        max_df=0.9,
        sublinear_tf=True
    )),
    ("clf", OneVsRestClassifier(
        LinearSVC(class_weight="balanced")
    ))
])

multi_pipeline.fit(X_multi, y_multi)
y_pred_multi = multi_pipeline.predict(X_multi)

print("\n===============================")
print(" MULTI-LABEL CLASSIFICATION (SVM)")
print("===============================")
print(classification_report(y_multi, y_pred_multi))

with open("hs_multilabel_model.pkl", "wb") as f:
    pickle.dump(multi_pipeline, f)

print("\n Model SVM Binary & Multi berhasil disimpan")
