# Wildfire Burn Severity Classification – Clear Fire, Alaska (2024)

This project models wildfire burn severity in Alaska’s 2024 Clear Fire using **Sentinel-2 imagery** and a **Random Forest classifier**. The complete workflow, results, and visualization are documented in `outputs/burn_severity_layout.pdf`.

## Overview

The pipeline preprocesses satellite imagery in **Google Earth Engine**, derives vegetation and moisture indices, and trains a Random Forest model in **Python** to classify burn severity.  
It reproduces **USGS dNBR-based severity thresholds**, showing how machine learning can automate and replicate traditional remote-sensing burn assessments.

## Methodology

1. **Data Preparation**  
   - Pre- and post-fire Sentinel-2 Level-2A imagery were selected for June–August 2023 (pre) and June–August 2024 (post).  
   - Cloudy pixels were masked using the QA60 band.  
   - Median composites were created and clipped to a 25-km buffer around the Clear Fire region.

2. **Feature Extraction**  
   Spectral bands (B2–B12) and four derived indices were included:
   - NDVI – vegetation health  
   - NDMI – canopy moisture  
   - NBR – burn ratio  
   - NDBI – built-up index  

3. **Change Detection**  
   - **dNBR** (difference in NBR) was computed from pre- and post-fire composites.  
   - Pixels were labeled using standard USGS thresholds:
     - 0 – Unburned / Very Low  
     - 1 – Low Severity  
     - 2 – Moderate-Low  
     - 3 – Moderate-High  
     - 4 – High Severity  

4. **Model Training**  
   - The Random Forest was trained on dNBR-derived labels as proxy ground truth.  
   - It learned spectral relationships associated with each severity level and classified every pixel in the scene.  
   - Model accuracy reached **99.98%**, confirming the workflow’s correctness and reproducibility.

5. **Output and Visualization**  
   - The predicted severity raster was exported at 10 m resolution (EPSG:4326).  
   - The final cartographic layout, `burn_severity_layout.pdf`, presents severity zones, legend, and data attribution.

## Tools and Skills Demonstrated

- **Google Earth Engine** – imagery filtering, compositing, and cloud masking  
- **Python (Rasterio, Scikit-learn, NumPy)** – machine-learning classification and data handling  
- **QGIS** – spatial visualization and layout design  
- **GDAL** – geospatial data transformation  

## Data Attribution

- **Sentinel-2 Level-2A:** Copernicus Open Access Hub  
- **Processing Platform:** Google Earth Engine  
- **Analysis:** Python-based Random Forest classification  

![Burn Severity Layout](outputs/burn_severity_layout.jpg)
