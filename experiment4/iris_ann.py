# Experiment 4: Multiclass Flower Classification using ANN (Iris)
# Pipeline: measurements -> scaling -> one-hot labels -> ANN (softmax) -> confusion matrix -> metrics -> comparison
import json
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier

tf.random.set_seed(42); np.random.seed(42)

# ---- 1. Load dataset ----
iris = load_iris(as_frame=True); df = iris.frame
names = list(iris.target_names); print(df.shape, df["target"].value_counts().to_dict())
s = df.groupby("target").head(2).copy(); s["species"] = [names[t] for t in s["target"]]
s.drop(columns="target").to_csv("sample_data.csv", index=False)
plt.figure(figsize=(4.6, 3.4))
for t, n in enumerate(names):
    m = df.target == t; plt.scatter(df[m].iloc[:, 2], df[m].iloc[:, 3], label=n, s=14)
plt.xlabel("petal length (cm)"); plt.ylabel("petal width (cm)"); plt.legend(); plt.title("Iris dataset: 3 species")
plt.tight_layout(); plt.savefig("fig_samples.png", dpi=150); plt.close()

# ---- 2. Preprocessing: stratified split, scaling, one-hot encoding ----
X, y = iris.data.values, iris.target.values
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
sc = StandardScaler(); Xs_tr = sc.fit_transform(X_tr).astype("float32"); Xs_te = sc.transform(X_te).astype("float32")
Y_tr = keras.utils.to_categorical(y_tr, 3); Y_te = keras.utils.to_categorical(y_te, 3)   # one-hot: setosa=[1,0,0] ...
print("one-hot example:", y_tr[0], "->", Y_tr[0])

# ---- 3. ANN: 4 -> 16 (ReLU) -> 8 (ReLU) -> 3 (Softmax) ----
inp = keras.Input(shape=(4,))
h1 = layers.Dense(16, activation="relu")(inp); h2 = layers.Dense(8, activation="relu")(h1)
out = layers.Dense(3, activation="softmax")(h2)
model = keras.Model(inp, out); model.summary()
model.compile(optimizer=keras.optimizers.Adam(1e-2), loss="categorical_crossentropy", metrics=["accuracy"])
hist = model.fit(Xs_tr, Y_tr, epochs=100, batch_size=8, validation_split=0.2, verbose=0)
print("final train acc %.3f val acc %.3f" % (hist.history["accuracy"][-1], hist.history["val_accuracy"][-1]))
fig, ax = plt.subplots(1, 2, figsize=(8, 3))
ax[0].plot(hist.history["loss"], label="train"); ax[0].plot(hist.history["val_loss"], label="val"); ax[0].set_title("Categorical cross-entropy"); ax[0].legend()
ax[1].plot(hist.history["accuracy"], label="train"); ax[1].plot(hist.history["val_accuracy"], label="val"); ax[1].set_title("Accuracy"); ax[1].legend()
plt.tight_layout(); plt.savefig("fig_curves.png", dpi=150); plt.close()

# ---- 4. Pipeline output for one flower ----
probe = keras.Model(inp, [h1, h2, out]); a1, a2, p = [t.numpy()[0] for t in probe(Xs_te[:1])]
fig, ax = plt.subplots(1, 4, figsize=(11, 2.6))
ax[0].bar(range(4), X_te[0]); ax[0].set_title("1. Raw (cm)"); ax[0].set_xticks(range(4)); ax[0].set_xticklabels(["SL", "SW", "PL", "PW"])
ax[1].bar(range(4), Xs_te[0], color="tab:orange"); ax[1].set_title("2. Scaled"); ax[1].set_xticks(range(4)); ax[1].set_xticklabels(["SL", "SW", "PL", "PW"])
ax[2].imshow(a1.reshape(4, 4), cmap="magma"); ax[2].axis("off"); ax[2].set_title("3. Hidden layer 1 (16)")
ax[3].bar(names, p, color="tab:green"); ax[3].set_title(f"4. Softmax\npred={names[p.argmax()]} (true={names[y_te[0]]})"); ax[3].tick_params(axis="x", labelsize=7)
plt.tight_layout(); plt.savefig("fig_pipeline.png", dpi=150); plt.close()

# ---- 5. Evaluation ----
y_pred = model.predict(Xs_te, verbose=0).argmax(1); cm = confusion_matrix(y_te, y_pred)
plt.figure(figsize=(4.2, 3.6)); sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=names, yticklabels=names)
plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title("Confusion matrix (30 test flowers)")
plt.tight_layout(); plt.savefig("fig_cm.png", dpi=150); plt.close()
TP = cm.diagonal(); FP = cm.sum(0) - TP; FN = cm.sum(1) - TP; TN = cm.sum() - TP - FP - FN
res = {"accuracy": accuracy_score(y_te, y_pred), "precision": precision_score(y_te, y_pred, average="macro"),
       "recall": recall_score(y_te, y_pred, average="macro"), "f1": f1_score(y_te, y_pred, average="macro"),
       "TP": TP.tolist(), "FP": FP.tolist(), "FN": FN.tolist(), "TN": TN.tolist(), "classes": names}
print({k: round(v, 4) for k, v in res.items() if isinstance(v, float)})

# ---- 6. Comparison (same split; also 5-fold CV for a less noisy view) ----
from sklearn.model_selection import cross_val_score
res["comparison"] = {"ANN (this experiment)": res["accuracy"]}
for n, m in {"Logistic Regression": LogisticRegression(max_iter=500), "SVM (RBF)": SVC(),
             "k-NN (k=5)": KNeighborsClassifier(5), "Random Forest": RandomForestClassifier(100, random_state=42)}.items():
    res["comparison"][n] = accuracy_score(y_te, m.fit(Xs_tr, y_tr).predict(Xs_te))
print(res["comparison"]); json.dump(res, open("results.json", "w"), indent=2)
