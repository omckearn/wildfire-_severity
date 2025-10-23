import rasterio
import numpy as np
import joblib
from pathlib import Path

base = Path(__file__).resolve().parents[1]
stack_path = base / "data" / "stacks" / "features_stack_clear_fire_2024_utm6n.tif"
model_path = base / "outputs" / "rf_model.joblib"
output_dir = base / "outputs"
output_dir.mkdir(exist_ok=True)
out_tif = output_dir / "predicted_severity.tif"

print("Loading model and feature stack...")
rf = joblib.load(model_path)

with rasterio.open(stack_path) as src:
    profile = src.profile
    profile.update(count=1, dtype=rasterio.uint8, compress='lzw')
    n_bands = src.count
    n_rows, n_cols = src.height, src.width

    print(f"Applying model to {n_rows*n_cols:,} pixels...")

    with rasterio.open(out_tif, "w", **profile) as dst:
        block_size = 1024
        for y_off in range(0, n_rows, block_size):
            height = min(block_size, n_rows - y_off)
            for x_off in range(0, n_cols, block_size):
                width = min(block_size, n_cols - x_off)
                window = rasterio.windows.Window(x_off, y_off, width, height)
                block = src.read(window=window).astype(np.float32)
                block = np.nan_to_num(block)
                flat = block.reshape(n_bands, -1).T

                preds = rf.predict(flat).astype(np.uint8)
                preds = preds.reshape(height, width)
                dst.write(preds, 1, window=window)

print(f"Predicted severity map saved to {out_tif}")
