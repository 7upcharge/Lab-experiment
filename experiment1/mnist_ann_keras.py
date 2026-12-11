# Experiment 1: Handwritten Digit Recognition using ANN (MNIST)
# Runs in Google Colab as-is. Pipeline: input image -> preprocessing -> hidden-layer
# feature extraction -> softmax classification -> confusion matrix -> metrics -> model comparison
import os, json, gzip, urllib.request
import numpy as np, matplotlib.pyplot as plt, seaborn as sns
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

tf.random.set_seed(42); np.random.seed(42)

# ---- 1. Load MNIST (Keras download; falls back to GitHub mirror if blocked) ----
def load_mnist():
    try:
        return keras.datasets.mnist.load_data()
    except Exception:
        base = "https://raw.githubusercontent.com/golbin/TensorFlow-MNIST/master/mnist/data/"
        def get(name, off, shape):
            if not os.path.exists(name): urllib.request.urlretrieve(base + name, name)
            return np.frombuffer(gzip.open(name).read(), np.uint8, offset=off).reshape(shape)
        return ((get("train-images-idx3-ubyte.gz", 16, (-1, 28, 28)), get("train-labels-idx1-ubyte.gz", 8, (-1,))),
                (get("t10k-images-idx3-ubyte.gz", 16, (-1, 28, 28)), get("t10k-labels-idx1-ubyte.gz", 8, (-1,))))

(x_train, y_train), (x_test, y_test) = load_mnist()
print("Train:", x_train.shape, "Test:", x_test.shape)

# ---- 2. Sample of the dataset: one image per digit ----
fig, ax = plt.subplots(2, 5, figsize=(8, 3.6))
for d, a in enumerate(ax.ravel()):
    a.imshow(x_train[np.where(y_train == d)[0][0]], cmap="gray"); a.set_title(f"Digit {d}"); a.axis("off")
plt.tight_layout(); plt.savefig("fig_samples.png", dpi=150); plt.close()

# ---- 3. Preprocessing: scale to [0,1], flatten 28x28 -> 784 ----
x_tr = (x_train / 255.0).astype("float32").reshape(-1, 784)
x_te = (x_test / 255.0).astype("float32").reshape(-1, 784)

# ---- 4. ANN: input -> Dense128 (ReLU) -> Dense64 (ReLU) -> Dense10 (Softmax) ----
inp = keras.Input(shape=(784,))
h1_ = layers.Dense(128, activation="relu", name="hidden1")(inp)
h2_ = layers.Dense(64, activation="relu", name="hidden2")(h1_)
out_ = layers.Dense(10, activation="softmax", name="output")(h2_)
model = keras.Model(inp, out_)
model.summary()
model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
hist = model.fit(x_tr, y_train, epochs=15, batch_size=128, validation_split=0.1, verbose=2)  # backpropagation

# ---- 5. Training curves ----
fig, ax = plt.subplots(1, 2, figsize=(8, 3))
ax[0].plot(hist.history["loss"], label="train"); ax[0].plot(hist.history["val_loss"], label="val"); ax[0].set_title("Loss"); ax[0].legend()
ax[1].plot(hist.history["accuracy"], label="train"); ax[1].plot(hist.history["val_accuracy"], label="val"); ax[1].set_title("Accuracy"); ax[1].legend()
plt.tight_layout(); plt.savefig("fig_curves.png", dpi=150); plt.close()

# ---- 6. Pipeline output for ONE image: input -> preprocessed -> hidden features -> prediction ----
i = 0
probe = keras.Model(inp, [h1_, h2_, out_])
h1, h2, out = [t.numpy()[0] for t in probe(x_te[i:i + 1])]
fig, ax = plt.subplots(1, 5, figsize=(12, 2.8))
ax[0].imshow(x_test[i], cmap="gray"); ax[0].set_title("1. Input image (28x28)")
ax[1].imshow(x_te[i].reshape(28, 28), cmap="viridis"); ax[1].set_title("2. Preprocessed\n(scaled 0-1, 784 inputs)")
ax[2].imshow(h1.reshape(8, 16), cmap="magma"); ax[2].set_title("3. Hidden layer 1\n(128 features)")
ax[3].imshow(h2.reshape(8, 8), cmap="magma"); ax[3].set_title("4. Hidden layer 2\n(64 features)")
ax[4].bar(range(10), out, color="tab:green"); ax[4].set_xticks(range(10)); ax[4].set_title(f"5. Softmax output\nPredicted = {out.argmax()}")
for a in ax[:4]: a.axis("off")
plt.tight_layout(); plt.savefig("fig_pipeline.png", dpi=150); plt.close()

# ---- 7. Evaluation ----
y_pred = model.predict(x_te, verbose=0).argmax(1)
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5.5, 4.6)); sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", annot_kws={"size": 7})
plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title("Confusion matrix (10,000 test images)")
plt.tight_layout(); plt.savefig("fig_cm.png", dpi=150); plt.close()

# per-class TP / FP / FN / TN
TP = cm.diagonal(); FP = cm.sum(0) - TP; FN = cm.sum(1) - TP; TN = cm.sum() - TP - FP - FN
res = {"accuracy": accuracy_score(y_test, y_pred),
       "precision": precision_score(y_test, y_pred, average="macro"),
       "recall": recall_score(y_test, y_pred, average="macro"),
       "f1": f1_score(y_test, y_pred, average="macro"),
       "TP": TP.tolist(), "FP": FP.tolist(), "FN": FN.tolist(), "TN": TN.tolist()}
print({k: round(v, 4) for k, v in res.items() if not isinstance(v, list)})
for d in range(10): print(f"digit {d}: TP={TP[d]} FP={FP[d]} FN={FN[d]} TN={TN[d]}")

# ---- 8. Comparison with other models (same train/test data) ----
others = {"Logistic Regression": LogisticRegression(max_iter=200),
          "Random Forest": RandomForestClassifier(100, n_jobs=-1, random_state=42),
          "k-NN (k=3)": KNeighborsClassifier(3, n_jobs=-1)}
comp = {"ANN (this experiment)": res["accuracy"]}
for name, m in others.items():
    comp[name] = accuracy_score(y_test, m.fit(x_tr, y_train).predict(x_te)); print(name, comp[name])
res["comparison"] = comp
json.dump(res, open("results.json", "w"), indent=2)
