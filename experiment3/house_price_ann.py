# Experiment 3: House Price Prediction using ANN regression (California Housing)
# Runs in Google Colab as-is. Pipeline: raw features -> scaling -> ANN (linear output) -> MAE/RMSE -> model comparison
import os, json
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor

tf.random.set_seed(42); np.random.seed(42)

# ---- 1. Load dataset (sklearn download; GitHub CSV mirror as fallback, same 8 features) ----
try:
    from sklearn.datasets import fetch_california_housing
    d = fetch_california_housing(as_frame=True); df = d.frame
except Exception:
    url = "https://raw.githubusercontent.com/ageron/handson-ml/master/datasets/housing/housing.csv"
    raw = pd.read_csv("housing.csv" if os.path.exists("housing.csv") else url)
    raw["total_bedrooms"] = raw["total_bedrooms"].fillna(raw["total_bedrooms"].median())
    df = pd.DataFrame({"MedInc": raw.median_income, "HouseAge": raw.housing_median_age,
                       "AveRooms": raw.total_rooms / raw.households, "AveBedrms": raw.total_bedrooms / raw.households,
                       "Population": raw.population, "AveOccup": raw.population / raw.households,
                       "Latitude": raw.latitude, "Longitude": raw.longitude,
                       "MedHouseVal": raw.median_house_value / 100000})
print(df.shape); print(df.describe().T[["mean", "min", "max"]])
df.head(5).round(3).to_csv("sample_data.csv", index=False)       # price unit = $100,000

X, y = df.drop(columns="MedHouseVal"), df["MedHouseVal"]
# ---- 2. Preprocessing: train/test split + standardisation (fit on train only) ----
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
sc = StandardScaler(); Xs_tr = sc.fit_transform(X_tr).astype("float32"); Xs_te = sc.transform(X_te).astype("float32")

# ---- 3. ANN regression: 8 -> 64 -> 32 -> 16 (ReLU) -> 1 (LINEAR) ----
inp = keras.Input(shape=(8,))
h1 = layers.Dense(64, activation="relu")(inp)
h2 = layers.Dense(32, activation="relu")(h1)
h2 = layers.Dense(16, activation="relu")(h2)
out = layers.Dense(1, activation="linear")(h2)           # linear activation: any real-valued price
model = keras.Model(inp, out); model.summary()
model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse", metrics=["mae"])
es = keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)   # stop when validation loss stops improving
hist = model.fit(Xs_tr, y_tr, epochs=150, batch_size=64, validation_split=0.1, callbacks=[es], verbose=2)

fig, ax = plt.subplots(1, 2, figsize=(8, 3))
ax[0].plot(hist.history["loss"], label="train"); ax[0].plot(hist.history["val_loss"], label="val"); ax[0].set_title("Loss (MSE)"); ax[0].legend()
ax[1].plot(hist.history["mae"], label="train"); ax[1].plot(hist.history["val_mae"], label="val"); ax[1].set_title("MAE"); ax[1].legend()
plt.tight_layout(); plt.savefig("fig_curves.png", dpi=150); plt.close()

# ---- 4. Evaluation ----
pred = model.predict(Xs_te, verbose=0).ravel()
mae = mean_absolute_error(y_te, pred); rmse = np.sqrt(mean_squared_error(y_te, pred)); r2 = r2_score(y_te, pred)
print(f"MAE={mae:.4f}  RMSE={rmse:.4f}  R2={r2:.4f}   (units of $100,000)")

fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
ax[0].scatter(y_te, pred, s=4, alpha=.4); ax[0].plot([0, 5], [0, 5], "r--"); ax[0].set_xlabel("Actual price ($100k)"); ax[0].set_ylabel("Predicted price ($100k)"); ax[0].set_title("Predicted vs actual")
ax[1].hist(pred - y_te, bins=60); ax[1].set_xlabel("Error = predicted - actual ($100k)"); ax[1].set_title("Error distribution")
plt.tight_layout(); plt.savefig("fig_pred.png", dpi=150); plt.close()

# first 10 test houses: actual vs predicted
tab = pd.DataFrame({"Actual ($)": (y_te.values[:10] * 1e5).round(0), "Predicted ($)": (pred[:10] * 1e5).round(0)})
tab["Abs error ($)"] = (tab["Actual ($)"] - tab["Predicted ($)"]).abs(); tab.to_csv("pred_table.csv", index=False); print(tab)

# ---- 5. Pipeline output for one house ----
probe = keras.Model(inp, [h1, out]); a1, p1 = probe(Xs_te[:1]); a1 = a1.numpy()[0]
fig, ax = plt.subplots(1, 3, figsize=(11, 2.8))
ax[0].bar(range(8), X_te.iloc[0].values / X_tr.max().values); ax[0].set_title("1. Raw features\n(shown relative to max)"); ax[0].set_xticks(range(8)); ax[0].set_xticklabels(X.columns, rotation=90, fontsize=6)
ax[1].bar(range(8), Xs_te[0], color="tab:orange"); ax[1].set_title("2. Scaled (mean 0, std 1)"); ax[1].set_xticks(range(8)); ax[1].set_xticklabels(X.columns, rotation=90, fontsize=6)
ax[2].imshow(a1.reshape(8, 8), cmap="magma"); ax[2].axis("off"); ax[2].set_title(f"3. Hidden layer (64)\n4. Output: ${p1.numpy()[0][0]*1e5:,.0f} (actual ${y_te.values[0]*1e5:,.0f})")
plt.tight_layout(); plt.savefig("fig_pipeline.png", dpi=150); plt.close()

# ---- 6. Comparison with other models ----
res = {"MAE": mae, "RMSE": rmse, "R2": r2, "comparison": {"ANN (this experiment)": {"MAE": mae, "RMSE": rmse, "R2": r2}}}
for n, m in {"Linear Regression": LinearRegression(), "k-NN (k=5)": KNeighborsRegressor(5),
             "Random Forest": RandomForestRegressor(100, n_jobs=-1, random_state=42)}.items():
    p = m.fit(Xs_tr, y_tr).predict(Xs_te)
    res["comparison"][n] = {"MAE": mean_absolute_error(y_te, p), "RMSE": float(np.sqrt(mean_squared_error(y_te, p))), "R2": r2_score(y_te, p)}
for k, v in res["comparison"].items(): print(k, {a: round(b, 4) for a, b in v.items()})
res["n"] = len(df); json.dump(res, open("results.json", "w"), indent=2)
