"""
Experiment 1: Handwritten Digit Recognition using ANN (MNIST)
Version A - ANN from scratch in NumPy (shows forward pass + backpropagation explicitly)

Architecture : 784 (input) -> 128 (ReLU) -> 64 (ReLU) -> 10 (Softmax)
Loss         : Categorical cross-entropy
Optimizer    : Mini-batch SGD with momentum
"""
import gzip, os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT_DIR = sys.argv[2] if len(sys.argv) > 2 else "."
rng = np.random.default_rng(42)


# ---------------------------------------------------------------- data
def load_images(path):
    with gzip.open(path, "rb") as f:
        return np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 784)

def load_labels(path):
    with gzip.open(path, "rb") as f:
        return np.frombuffer(f.read(), np.uint8, offset=8)

X_train = load_images(os.path.join(DATA_DIR, "train-images-idx3-ubyte.gz")).astype(np.float32) / 255.0
y_train = load_labels(os.path.join(DATA_DIR, "train-labels-idx1-ubyte.gz"))
X_test = load_images(os.path.join(DATA_DIR, "t10k-images-idx3-ubyte.gz")).astype(np.float32) / 255.0
y_test = load_labels(os.path.join(DATA_DIR, "t10k-labels-idx1-ubyte.gz"))
print("Train:", X_train.shape, y_train.shape, " Test:", X_test.shape, y_test.shape)

# hold out 10% of training data for validation
perm = rng.permutation(len(X_train))
n_val = 6000
val_idx, tr_idx = perm[:n_val], perm[n_val:]
X_val, y_val = X_train[val_idx], y_train[val_idx]
X_tr, y_tr = X_train[tr_idx], y_train[tr_idx]


# ---------------------------------------------------------------- helpers
def one_hot(y, k=10):
    out = np.zeros((len(y), k), np.float32)
    out[np.arange(len(y)), y] = 1
    return out

def relu(z):
    return np.maximum(0, z)

def softmax(z):
    z = z - z.max(axis=1, keepdims=True)          # numerical stability
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

def cross_entropy(p, y):
    return -np.mean(np.log(p[np.arange(len(y)), y] + 1e-9))


# ---------------------------------------------------------------- network
sizes = [784, 128, 64, 10]
# He initialisation (suited to ReLU)
W = [rng.normal(0, np.sqrt(2.0 / sizes[i]), (sizes[i], sizes[i + 1])).astype(np.float32) for i in range(3)]
b = [np.zeros((1, sizes[i + 1]), np.float32) for i in range(3)]
vW = [np.zeros_like(w) for w in W]
vb = [np.zeros_like(x) for x in b]

def forward(X):
    z1 = X @ W[0] + b[0]; a1 = relu(z1)
    z2 = a1 @ W[1] + b[1]; a2 = relu(z2)
    z3 = a2 @ W[2] + b[2]; a3 = softmax(z3)
    return (X, z1, a1, z2, a2, a3)

def backward(cache, y):
    """Backpropagation: chain rule applied layer by layer, output -> input."""
    X, z1, a1, z2, a2, p = cache
    m = len(y)
    dz3 = (p - one_hot(y)) / m                     # softmax + CE gradient
    dW3 = a2.T @ dz3;   db3 = dz3.sum(0, keepdims=True)
    da2 = dz3 @ W[2].T
    dz2 = da2 * (z2 > 0)                           # ReLU derivative
    dW2 = a1.T @ dz2;   db2 = dz2.sum(0, keepdims=True)
    da1 = dz2 @ W[1].T
    dz1 = da1 * (z1 > 0)
    dW1 = X.T @ dz1;    db1 = dz1.sum(0, keepdims=True)
    return [dW1, dW2, dW3], [db1, db2, db3]

def predict(X):
    return forward(X)[-1].argmax(axis=1)

def evaluate(X, y):
    p = forward(X)[-1]
    return cross_entropy(p, y), (p.argmax(1) == y).mean()


# ---------------------------------------------------------------- training
EPOCHS, BATCH, LR, MOM = 30, 64, 0.05, 0.9
hist = {"loss": [], "acc": [], "val_loss": [], "val_acc": []}

for ep in range(1, EPOCHS + 1):
    order = rng.permutation(len(X_tr))
    for s in range(0, len(order), BATCH):
        idx = order[s:s + BATCH]
        grads_W, grads_b = backward(forward(X_tr[idx]), y_tr[idx])
        for i in range(3):
            vW[i] = MOM * vW[i] - LR * grads_W[i]; W[i] += vW[i]
            vb[i] = MOM * vb[i] - LR * grads_b[i]; b[i] += vb[i]
    l, a = evaluate(X_tr, y_tr)
    vl, va = evaluate(X_val, y_val)
    for k, v in zip(hist, (l, a, vl, va)):
        hist[k].append(float(v))
    print(f"Epoch {ep:2d}/{EPOCHS}  loss={l:.4f} acc={a:.4f}  val_loss={vl:.4f} val_acc={va:.4f}")


# ---------------------------------------------------------------- evaluation
test_loss, test_acc = evaluate(X_test, y_test)
y_pred = predict(X_test)
print(f"\nTEST ACCURACY: {test_acc * 100:.2f}%   (test loss {test_loss:.4f})")

cm = np.zeros((10, 10), int)
for t, p in zip(y_test, y_pred):
    cm[t, p] += 1
per_class = cm.diagonal() / cm.sum(1)
for d in range(10):
    print(f"  digit {d}: {per_class[d] * 100:.2f}%")

with open(os.path.join(OUT_DIR, "results_numpy.json"), "w") as f:
    json.dump({"test_accuracy": float(test_acc), "test_loss": float(test_loss),
               "per_class_accuracy": per_class.tolist(), "history": hist,
               "config": {"layers": sizes, "epochs": EPOCHS, "batch": BATCH, "lr": LR, "momentum": MOM}}, f, indent=2)

# ---------------------------------------------------------------- plots
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(hist["loss"], label="train"); ax[0].plot(hist["val_loss"], label="validation")
ax[0].set_title("Loss"); ax[0].set_xlabel("Epoch"); ax[0].legend()
ax[1].plot(hist["acc"], label="train"); ax[1].plot(hist["val_acc"], label="validation")
ax[1].set_title("Accuracy"); ax[1].set_xlabel("Epoch"); ax[1].legend()
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "training_curves.png"), dpi=140); plt.close()

fig, ax = plt.subplots(figsize=(6.5, 5.5))
ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(10)); ax.set_yticks(range(10))
ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"Confusion matrix (test acc {test_acc * 100:.2f}%)")
for i in range(10):
    for j in range(10):
        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                color="white" if cm[i, j] > cm.max() / 2 else "black")
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "confusion_matrix.png"), dpi=140); plt.close()

fig, axes = plt.subplots(3, 6, figsize=(10, 5.5))
pick = rng.choice(len(X_test), 18, replace=False)
for a, i in zip(axes.ravel(), pick):
    a.imshow(X_test[i].reshape(28, 28), cmap="gray"); a.axis("off")
    ok = y_pred[i] == y_test[i]
    a.set_title(f"pred {y_pred[i]} / true {y_test[i]}", color="green" if ok else "red", fontsize=9)
plt.suptitle("Sample predictions on the test set"); plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "sample_predictions.png"), dpi=140); plt.close()

wrong = np.where(y_pred != y_test)[0][:18]
fig, axes = plt.subplots(3, 6, figsize=(10, 5.5))
for a, i in zip(axes.ravel(), wrong):
    a.imshow(X_test[i].reshape(28, 28), cmap="gray"); a.axis("off")
    a.set_title(f"pred {y_pred[i]} / true {y_test[i]}", color="red", fontsize=9)
plt.suptitle("Misclassified examples"); plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "misclassified.png"), dpi=140); plt.close()
print("Saved plots + results_numpy.json")
