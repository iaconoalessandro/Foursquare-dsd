# Foursquare-dsd

**Distributed Data Analysis & Mining — Group 1**  
**Authors:** Alessandro Iacono, Irene Mungo

End-to-end distributed data analysis and urban mobility mining project built on the **Foursquare TIST2015** global check-in dataset and **Transport for London (TfL)** open mobility data, with a focus on **London** and cross-city comparisons using **H3** spatial indexing.

---

## Project Overview

The project explores human mobility and urban venue dynamics through a full data mining pipeline:
- **Exploratory Data Analysis & Preprocessing:** cleaning raw Foursquare check-ins, building spatial-temporal H3 zone profiles, time slots, and user check-in transitions.
- **Unsupervised Learning:** clustering urban zones by venue and temporal activity profiles.
- **Supervised Learning:** predicting daily check-in volumes (regression) and next check-in venue categories (classification).
- **Pattern Mining:** discovering frequent sequential and co-occurring venue category patterns.
- **Applied Urban Mobility (London):**
  - Comparing TfL bike-sharing activity and bicycle parking supply near selected London stations.
  - Simulating standby fleet allocation across H3 cells using observed check-in transitions.

---

## Repository Structure

```text
.
├── data/
│   ├── maps/                 # London boundaries, basemaps, and Leaflet assets
│   ├── processed/            # Parquet outputs (checkins_clean, transitions, zone_profiles, zone_slots)
│   └── raw/
│       ├── tfl/              # TfL Santander Cycles & cycle parking extracts
│       └── dataset_TIST2015/ # (Git-ignored, ~2.3 GB) Raw Foursquare TIST2015 dataset
├── docs/                     # Supporting figures and category study outputs
├── notebooks/                # Sequential analysis notebooks (01 to 08)
├── outputs/                  # Saved clustering and mobility results
├── src/
│   └── foursquare/           # Reusable Python modules for preprocessing, modeling, and visualization
└── tests/                    # Unit and reproducibility tests
```

---

## Notebooks

| # | Notebook | Focus |
|---|----------|-------|
| 01 | `notebooks/01_eda.ipynb` | Exploratory data analysis with an eye on urban mobility |
| 02 | `notebooks/02_preprocessing_foursquare.ipynb` | Data cleaning, H3 indexing, transitions, and zone profiles |
| 03 | `notebooks/03_clustering.ipynb` | Clustering of urban zone profiles |
| 04 | `notebooks/04_regression.ipynb` | Regression of daily check-in counts |
| 05 | `notebooks/05_classification.ipynb` | Classification of the next check-in category |
| 06 | `notebooks/06_pattern_mining.ipynb` | Pattern mining of venue categories |
| 07 | `notebooks/07_bike_sharing_and_parking.ipynb` | London bike sharing and bicycle parking supply (TfL) |
| 08 | `notebooks/08_taxi_and_ride_hailing.ipynb` | Simulated standby fleet allocation in London (H3 transitions) |

---

## Notes on Data & Tests

- **Large Raw Dataset Excluded:** `data/raw/dataset_TIST2015/` (~2.3 GB) is excluded via `.gitignore` to stay within GitHub file size limits. Preprocessed Parquet tables in `data/processed/` and TfL extracts in `data/raw/tfl/` are included so downstream notebooks and models can run directly.
- **Tests:** Run the test suite from the repository root with:
  ```bash
  pytest tests/
  ```
