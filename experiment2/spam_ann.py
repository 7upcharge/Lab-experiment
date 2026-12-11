# Experiment 2: Spam Classification using ANN (SMS Spam Collection)
# Runs as-is in Google Colab (downloads the dataset from GitHub if sms.tsv is not present).
# Pipeline: clean text -> TF-IDF features -> ANN (sigmoid output) -> confusion matrix, precision, recall, accuracy

# %% 1. Imports
import os, re
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, precision_score, recall_score, f1_score

tf.random.set_seed(42); np.random.seed(42)

# %% 2. Load dataset (label <tab> message)
URL = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
path = "sms.tsv" if os.path.exists("sms.tsv") else URL
df = pd.read_csv(path, sep="\t", header=None, names=["label", "message"])
print(df.shape); print(df["label"].value_counts())

# %% 3. Preprocessing: lowercase, strip URLs/numbers/punctuation, remove stop words
def clean(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " url ", text)
    text = re.sub(r"\d+", " num ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return " ".join(w for w in text.split() if w not in ENGLISH_STOP_WORDS)

df["clean"] = df["message"].apply(clean)
df["y"] = (df["label"] == "spam").astype(int)      # spam = 1, ham = 0

# %% 4. Train/test split (stratified keeps the spam ratio equal in both sets)
X_tr_txt, X_te_txt, y_tr, y_te = train_test_split(
    df["clean"], df["y"], test_size=0.2, random_state=42, stratify=df["y"])

# %% 5. Feature extraction: TF-IDF (fit on train only to avoid leakage)
tfidf = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), min_df=2)
X_tr = tfidf.fit_transform(X_tr_txt).toarray().astype("float32")
X_te = tfidf.transform(X_te_txt).toarray().astype("float32")
print("Feature matrix:", X_tr.shape, X_te.shape)

# %% 6. ANN: input -> Dense(64) -> Dense(32) -> Dense(1, sigmoid)
model = keras.Sequential([
    layers.Input(shape=(X_tr.shape[1],)),
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(32, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(1, activation="sigmoid"),     # outputs P(spam) in [0,1]
])
model.summary()
model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy", metrics=["accuracy"])

# %% 7. Train (class_weight compensates for spam being only ~13% of the data)
w = len(y_tr) / (2 * np.bincount(y_tr))
history = model.fit(X_tr, y_tr, epochs=15, batch_size=32, validation_split=0.1,
                    class_weight={0: w[0], 1: w[1]}, verbose=2)

# %% 8. Evaluate: threshold sigmoid output at 0.5
y_prob = model.predict(X_te, verbose=0).ravel()
y_pred = (y_prob >= 0.5).astype(int)
print(f"\nAccuracy : {accuracy_score(y_te, y_pred)*100:.2f}%")
print(f"Precision: {precision_score(y_te, y_pred)*100:.2f}%")
print(f"Recall   : {recall_score(y_te, y_pred)*100:.2f}%")
print(f"F1-score : {f1_score(y_te, y_pred)*100:.2f}%")
print(classification_report(y_te, y_pred, target_names=["ham", "spam"], digits=4))

# %% 9. Plots
cm = confusion_matrix(y_te, y_pred)
plt.figure(figsize=(5, 4.5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["ham", "spam"], yticklabels=["ham", "spam"])
plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title("Confusion matrix")
plt.tight_layout(); plt.savefig("confusion_matrix.png", dpi=140); plt.show()

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(history.history["loss"], label="train"); ax[0].plot(history.history["val_loss"], label="val")
ax[0].set_title("Loss"); ax[0].legend()
ax[1].plot(history.history["accuracy"], label="train"); ax[1].plot(history.history["val_accuracy"], label="val")
ax[1].set_title("Accuracy"); ax[1].legend()
plt.tight_layout(); plt.savefig("training_curves.png", dpi=140); plt.show()

# %% 10. Predict new messages
def predict_message(msg):
    p = model.predict(tfidf.transform([clean(msg)]).toarray().astype("float32"), verbose=0)[0][0]
    return ("SPAM" if p >= 0.5 else "NOT SPAM"), float(p)

for m in ["Congratulations! You won a free prize. Call 09061701461 now to claim",
          "Hey, are we still meeting for lunch tomorrow?",
          "URGENT! Your account has been selected for a cash reward, txt WIN to 80082"]:
    print(predict_message(m), "<-", m)

# %% 11. Report outputs: TP/FP/TN/FN, pipeline example, comparison with other models
import json, textwrap
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier

tn, fp, fn, tp = cm.ravel()
print(f"TP={tp} FP={fp} FN={fn} TN={tn}")

# one example message through every stage
msg = df.loc[df["y"] == 1, "message"].iloc[3]
vec = tfidf.transform([clean(msg)])
names = np.array(tfidf.get_feature_names_out())
top = np.argsort(vec.toarray()[0])[::-1][:6]
prob = float(model.predict(vec.toarray().astype("float32"), verbose=0)[0][0])
stages = [("1. Raw message", msg), ("2. After preprocessing", clean(msg)),
          ("3. TF-IDF features (top 6)", ", ".join(f"{names[j]}={vec[0, j]:.2f}" for j in top)),
          ("4. ANN sigmoid output", f"P(spam) = {prob:.4f}  ->  {'SPAM' if prob >= 0.5 else 'NOT SPAM'}")]
fig, ax = plt.subplots(figsize=(9, 3.2)); ax.axis("off")
for k, (t, s) in enumerate(stages):
    ax.text(0, 1 - k * 0.26, t, fontsize=9, fontweight="bold", va="top")
    ax.text(0.30, 1 - k * 0.26, "\n".join(textwrap.wrap(s, 80)), fontsize=8, va="top", family="monospace")
plt.savefig("fig_pipeline.png", dpi=150, bbox_inches="tight"); plt.close()

comp = {"ANN (this experiment)": accuracy_score(y_te, y_pred)}
rows = {"ANN (this experiment)": (precision_score(y_te, y_pred), recall_score(y_te, y_pred), f1_score(y_te, y_pred))}
for name, m in {"Naive Bayes": MultinomialNB(), "Logistic Regression": LogisticRegression(max_iter=1000),
                "Linear SVM": LinearSVC(), "Random Forest": RandomForestClassifier(200, random_state=42, n_jobs=-1)}.items():
    p = m.fit(X_tr, y_tr).predict(X_te)
    comp[name] = accuracy_score(y_te, p); rows[name] = (precision_score(y_te, p), recall_score(y_te, p), f1_score(y_te, p))
for k in rows: print(f"{k:24s} acc={comp[k]:.4f} P={rows[k][0]:.4f} R={rows[k][1]:.4f} F1={rows[k][2]:.4f}")
json.dump({"accuracy": comp["ANN (this experiment)"], "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
           "comparison": {k: {"acc": comp[k], "precision": rows[k][0], "recall": rows[k][1], "f1": rows[k][2]} for k in rows},
           "n_total": len(df), "n_spam": int(df["y"].sum())}, open("results.json", "w"), indent=2)
