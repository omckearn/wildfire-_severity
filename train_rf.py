import rasterio
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import joblib
from pathlib import Path

base = Path(__file__).resolve().parents[1]
stack_path = base / "data" / "stacks" / "features_stack_clear_fire_2024_utm6n.tif"
label_path = base / "data" / "labels" / "labels_severity_clear_fire_2024_utm6n.tif"
output_dir = base / "outputs"
output_dir.mkdir(exist_ok=True)

print("Loading data...")
with rasterio.open(stack_path) as src:
    X = src.read().astype(np.float32)
    profile = src.profile

n_bands, n_rows, n_cols = X.shape
X = X.reshape(n_bands, -1).T

with rasterio.open(label_path) as src:
    y = src.read(1).astype(np.int8).reshape(-1)

mask = (y >= 0) & np.isfinite(X).all(axis=1)
X = X[mask]
y = y[mask]

print(f"Valid samples: {len(y):,}")

n_samples = 500_000
if len(y) > n_samples:
    idx = np.random.choice(len(y), n_samples, replace=False)
    X = X[idx]
    y = y[idx]
    print(f"Subsampled to {len(y):,} pixels for training")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

print("Training Random Forest...")
rf = RandomForestClassifier(
    n_estimators=100,
    max_depth=None,
    n_jobs=-1,
    random_state=42
)
rf.fit(X_train, y_train)

y_pred = rf.predict(X_test)
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred, digits=3))

model_path = output_dir / "rf_model.joblib"
joblib.dump(rf, model_path)
print(f"\nModel saved to {model_path}")

np.save(output_dir / "feature_order.npy", np.arange(n_bands))
print("Feature metadata saved.")
