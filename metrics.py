import rasterio
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, cohen_kappa_score
from pathlib import Path
import pandas as pd

base = Path(__file__).resolve().parents[1]
pred_path = base / "outputs" / "predicted_severity.tif"
label_path = base / "data" / "labels" / "labels_severity_clear_fire_2024_utm6n.tif"
output_dir = base / "outputs"
output_dir.mkdir(exist_ok=True)

print("Loading rasters...")
with rasterio.open(pred_path) as p, rasterio.open(label_path) as l:
    pred = p.read(1)
    label = l.read(1)

mask = (label >= 0) & np.isfinite(pred)
pred = pred[mask]
label = label[mask]

print(f"Valid comparison pixels: {len(label):,}")

cm = confusion_matrix(label, pred, labels=[0,1,2,3,4])
report = classification_report(label, pred, labels=[0,1,2,3,4], digits=3, output_dict=True)
kappa = cohen_kappa_score(label, pred)

cm_df = pd.DataFrame(cm, index=[f"True_{i}" for i in range(5)], columns=[f"Pred_{i}" for i in range(5)])
report_df = pd.DataFrame(report).transpose()

cm_df.to_csv(output_dir / "confusion_matrix.csv")
report_df.to_csv(output_dir / "classification_report.csv")

print("\nConfusion Matrix:")
print(cm_df)
print("\nCohen's Kappa:", round(kappa, 3))
print("\nClassification Report:")
print(report_df.round(3))
print("\nSaved metrics to outputs/confusion_matrix.csv and outputs/classification_report.csv")
