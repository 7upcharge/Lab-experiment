# Experiment 5: Effect of hidden layers and hyperparameters on ANN performance (Breast Cancer Wisconsin)
import json
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

# ---- 1. Load dataset: 569 tumours, 30 features, label 0 = malignant, 1 = benign ----
bc = load_breast_cancer(as_frame=True); df = bc.frame
print(df.shape, df["target"].value_counts().to_dict())
cols = ["mean radius", "mean texture", "mean perimeter", "mean area", "mean smoothness"]
smp = pd.concat([df[df.target == 1][cols].head(3).assign(class_="benign (normal)"),
                 df[df.target == 0][cols].head(3).assign(class_="malignant (abnormal)")]).round(3)
smp.to_csv("sample_data.csv", index=False)

# ---- 2. Preprocessing: stratified split + standardisation ----
X, y = bc.data.values, bc.target.values
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
sc = StandardScaler(); X_tr = sc.fit_transform(X_tr).astype("float32"); X_te = sc.transform(X_te).astype("float32")

# ---- 3. Experiment configurations ----
def build(hidden, lr, drop):
    m = keras.Sequential([layers.Input(shape=(30,))])
    for u in hidden:
        m.add(layers.Dense(u, activation="relu"))
        if drop: m.add(layers.Dropout(drop))
    m.add(layers.Dense(1, activation="sigmoid"))
    m.compile(optimizer=keras.optimizers.Adam(lr), loss="binary_crossentropy", metrics=["accuracy"]); return m

configs = {  # name: (hidden layers, learning rate, batch size, epochs, dropout)
    "A: 1x2, lr=1e-4, 20 ep (tiny)":     ([2],               1e-4, 32,  20, 0.0),
    "B: 2x(16,8), lr=1e-3, 50 ep (base)": ([16, 8],          1e-3, 32,  50, 0.0),
    "C: 4x(128,128,64,64), 200 ep":      ([128, 128, 64, 64], 1e-3, 16, 200, 0.0),
    "D: C + dropout 0.5":                ([128, 128, 64, 64], 1e-3, 16, 200, 0.5),
    "E: B with lr=0.1":                  ([16, 8],           1e-1, 32,  50, 0.0),
    "F: B with batch=256":               ([16, 8],           1e-3, 256, 50, 0.0),
}
results, histories, models = {}, {}, {}
for name, (hid, lr, bs, ep, dr) in configs.items():
    tf.random.set_seed(42); np.random.seed(42)
    m = build(hid, lr, dr)
    h = m.fit(X_tr, y_tr, epochs=ep, batch_size=bs, validation_split=0.2, verbose=0).history
    histories[name] = h; models[name] = m
    te_loss, te_acc = m.evaluate(X_te, y_te, verbose=0)
    results[name] = {"train_acc": h["accuracy"][-1], "val_acc": h["val_accuracy"][-1], "test_acc": te_acc,
                     "train_loss": h["loss"][-1], "val_loss": h["val_loss"][-1], "min_val_loss": min(h["val_loss"]),
                     "best_epoch": int(np.argmin(h["val_loss"])) + 1, "epochs": ep, "params": m.count_params()}
    print(name, {k: round(v, 4) for k, v in results[name].items()})

# ---- 4. Plots: loss and accuracy curves for every configuration ----
for key, title, fn in [("loss", "Loss (binary cross-entropy)", "fig_loss.png"), ("accuracy", "Accuracy", "fig_acc.png")]:
    fig, ax = plt.subplots(2, 3, figsize=(11, 5.2))
    for a, (name, h) in zip(ax.ravel(), histories.items()):
        a.plot(h[key], label="train"); a.plot(h["val_" + key], label="val"); a.set_title(name, fontsize=8); a.legend(fontsize=7)
    fig.suptitle(title); plt.tight_layout(); plt.savefig(fn, dpi=150); plt.close()

# ---- 5. Confusion matrix of baseline model B (positive class = malignant) ----
mB = models["B: 2x(16,8), lr=1e-3, 50 ep (base)"]      # reuse the trained baseline model
pB = (mB.predict(X_te, verbose=0).ravel() >= 0.5).astype(int)
mal_true, mal_pred = (y_te == 0).astype(int), (pB == 0).astype(int)
cm = confusion_matrix(mal_true, mal_pred); tn, fp, fn, tp = cm.ravel()
plt.figure(figsize=(4.2, 3.6)); sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["benign", "malignant"], yticklabels=["benign", "malignant"])
plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title("Confusion matrix - config B")
plt.tight_layout(); plt.savefig("fig_cm.png", dpi=150); plt.close()
res = {"results": results, "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
       "B_metrics": {"accuracy": accuracy_score(mal_true, mal_pred), "precision": precision_score(mal_true, mal_pred),
                     "recall": recall_score(mal_true, mal_pred), "f1": f1_score(mal_true, mal_pred)}}
print(res["B_metrics"], tp, fp, fn, tn)

# ---- 6. Comparison with other models ----
res["comparison"] = {"ANN config B": accuracy_score(y_te, pB)}
for n, m in {"Logistic Regression": LogisticRegression(max_iter=1000), "SVM (RBF)": SVC(),
             "Random Forest": RandomForestClassifier(100, random_state=42)}.items():
    res["comparison"][n] = accuracy_score(y_te, m.fit(X_tr, y_tr).predict(X_te))
print(res["comparison"])
fig, ax = plt.subplots(figsize=(8, 3))
names = list(results); ax.bar(range(len(names)), [results[n]["test_acc"] for n in names], color="tab:blue")
ax.set_xticks(range(len(names))); ax.set_xticklabels([n.split(":")[0] for n in names]); ax.set_ylim(0.8, 1); ax.set_ylabel("Test accuracy"); ax.set_title("Test accuracy per configuration")
plt.tight_layout(); plt.savefig("fig_bar.png", dpi=150); plt.close()
json.dump(res, open("results.json", "w"), indent=2)
