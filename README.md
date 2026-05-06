# Above-Ground Biomass Estimation Using Sentinel-2 Imagery and U-Net

## 1. Introduction

This repository presents a deep learning framework for estimating Above-Ground Biomass (AGB) in the Dhaka District, Bangladesh. The approach integrates multispectral satellite imagery from Sentinel-2 with ground-truth field measurements to train a U-Net convolutional neural network for pixel-wise biomass regression.

The entire pipeline is designed to run on **Google Colab** with GPU acceleration, leveraging **Google Earth Engine (GEE)** for satellite data acquisition and **PyTorch** for model development.

## 2. Objective

- Develop a reproducible, end-to-end pipeline for AGB estimation using freely available satellite data.
- Demonstrate the effectiveness of U-Net with spectral embedding for capturing spatial and spectral patterns in vegetation biomass.
- Employ spatial cross-validation to ensure robust generalization across geographically distinct areas.

## 3. Study Area

The study focuses on **Dhaka District, Bangladesh**, delineated using the FAO Global Administrative Unit Layers (GAUL) Level-2 dataset. The administrative boundary is programmatically retrieved from GEE, ensuring reproducibility and spatial accuracy.

## 4. Data Sources

| Data | Source | Resolution | Description |
|------|--------|------------|-------------|
| Satellite Imagery | Sentinel-2 (COPERNICUS/S2_SR_HARMONIZED) | 25 m | 10 spectral bands (B2–B12) + 3 derived indices |
| Study Area Boundary | FAO GAUL Level-2 | Vector | Dhaka District administrative boundary |
| Field Data | `biomass_data.csv` | Point | Ground-truth biomass measurements (Mg/ha) with lat/lon |

### Sentinel-2 Bands Used

| Band | Wavelength (nm) | Description |
|------|-----------------|-------------|
| B2 | 490 | Blue |
| B3 | 560 | Green |
| B4 | 665 | Red |
| B5 | 705 | Red Edge 1 |
| B6 | 740 | Red Edge 2 |
| B7 | 783 | Red Edge 3 |
| B8 | 842 | NIR |
| B8A | 865 | NIR Narrow |
| B11 | 1610 | SWIR 1 |
| B12 | 2190 | SWIR 2 |

## 5. Methodology

### 5.1 Data Acquisition and Preprocessing
- Cloud-free median composites are generated from Sentinel-2 SR Harmonized imagery for the year 2023.
- Cloud masking is performed using the QA60 bitmask band.
- Reflectance values are scaled by dividing by 10,000.

### 5.2 Feature Engineering (Vegetation Indices)
Three vegetation indices are computed and appended as additional input channels:

**Normalized Difference Vegetation Index (NDVI):**

$$NDVI = \frac{NIR - Red}{NIR + Red}$$

**Enhanced Vegetation Index (EVI):**

$$EVI = 2.5 \times \frac{NIR - Red}{NIR + 6 \times Red - 7.5 \times Blue + 1}$$

**Soil Adjusted Vegetation Index (SAVI):**

$$SAVI = 1.5 \times \frac{NIR - Red}{NIR + Red + 0.5}$$

This yields a total of **13 input channels** (10 spectral bands + 3 indices).

### 5.3 Model Architecture

The model consists of two main components:

**Satellite Embedding Module:**
- Two convolutional layers with BatchNorm and GELU activation.
- A channel attention mechanism (Squeeze-and-Excitation style) that learns the relative importance of each spectral feature.

**U-Net Encoder-Decoder:**
- 3-level encoder with MaxPooling and DoubleConv blocks.
- Bottleneck layer at the deepest level.
- 3-level decoder with transposed convolutions and skip connections.
- Sigmoid output layer producing values in [0, 1], rescaled to biomass units (Mg/ha).

### 5.4 Loss Function

A combined loss is used for robust regression:

$$\mathcal{L} = 0.7 \times MSE + 0.3 \times L1$$

### 5.5 Spatial Train/Test Split

To prevent spatial autocorrelation-induced data leakage, the dataset is partitioned using a **spatial block splitting** strategy. Geographic tile rows are assigned to train, validation, and test sets, ensuring that no neighboring patches appear across splits.

## 6. Repository Structure

```
biomass_study/
├── README.md                          # This file
├── biomass_estimation_unet.ipynb      # Complete Colab notebook
└── biomass_data.csv                   # Sample field survey data (100 points)
```

## 7. How to Run

1. Open `biomass_estimation_unet.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Set runtime to **GPU** (Runtime > Change runtime type > T4 GPU).
3. Upload `biomass_data.csv` to `/content/data/` within the Colab environment.
4. Run all cells sequentially.

## 8. Requirements

The notebook automatically installs all dependencies. Key libraries include:
- `earthengine-api`, `geemap` — GEE integration
- `torch`, `torchvision` — Deep learning
- `rasterio`, `geopandas` — Geospatial processing
- `scikit-learn` — Evaluation metrics
- `matplotlib`, `seaborn` — Visualization

## 9. License

This project is provided for academic and research purposes.
