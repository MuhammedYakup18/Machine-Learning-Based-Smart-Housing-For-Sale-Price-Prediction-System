# 🏠 Machine Learning Based Smart Housing Sale Price Prediction System

This project is an end-to-end machine learning system that predicts residential property sale prices for **Istanbul, Ankara, and Izmir** using real estate listing data. The project started with small district-level experiments, was then expanded to Istanbul, and finally reached its current scope of Turkey's three largest cities.

The goal of the project is not only to train a machine learning model. The system includes the full pipeline: web scraping, partial CSV generation, data merging, data cleaning, leakage control, feature engineering, model training, model evaluation, chart generation, and a Streamlit-based user interface.

> Capstone Project · Computer Engineering · 2025–2026 Academic Year

---

## 🎯 Project Summary

The dataset was collected from **Emlakjet** real estate listings using Selenium-based web scraping scripts. Data collection was not performed with a single script. Instead, cities and districts were divided into multiple scraping parts. This made the process faster, allowed multiple terminals to run at the same time, and reduced the risk of losing all progress if an internet issue, browser crash, or script error occurred.

The partial CSV files were later merged into city-level datasets. During training, listing fields such as price, square meters, room count, building age, floor information, deed status, heating type, listing features, and neighbourhood-level demographic data were converted into model-ready features. Missing, incorrect, illogical, or leakage-risk columns were removed or controlled.

The final model is a **4-model stacking ensemble** that combines **XGBoost, CatBoost, LightGBM, and RandomForest** as base models and uses a **Ridge regression meta learner**. The web interface was developed with Streamlit. When the user selects a city, district, and neighbourhood, the system automatically matches the selected neighbourhood with demographic data and sends those values to the model.

---

## 📊 Final Model Performance

The following results belong to the latest leakage-reduced final model evaluated on the test set.

| Metric | Value |
|---|---:|
| MAE | 1,205,594 TL |
| Normalized MAE | 15.83% |
| MAPE | 15.58% |
| MdAPE | 11.60% |
| RMSE | 2,167,608 TL |
| R² Score | 0.8834 |
| Median AE | 649,320 TL |
| Test Set | 3,244 listings |
| Model Architecture | XGBoost + CatBoost + LightGBM + RandomForest → Ridge Stacking |

Earlier experiments reached lower error values, but some of those results were affected by leakage. In particular, features that directly or indirectly revealed the price, such as price-per-square-meter relationships, made the model appear better than it actually was. The final model intentionally removes or controls those leakage risks, so its error rate is more realistic and its predictions are more reliable inside the user interface.

---

## 🏙️ City-Level Results

| City | Test Listings | MAE | MAE % | Average Price |
|---|---:|---:|---:|---:|
| Ankara | 729 | 747,700 TL | 14.08% | 5,310,124 TL |
| Istanbul | 1,868 | 1,299,194 TL | 15.42% | 8,422,711 TL |
| Izmir | 647 | 1,451,286 TL | 18.39% | 7,893,311 TL |

Izmir has a higher error rate because of data distribution, different price ranges, and lower sample availability in some districts and neighbourhoods. This is expected in large-scale real estate price prediction problems, especially when listings are entered manually and prices are subjective.

---

## 🧠 Model Approach

At the beginning of the project, XGBoost, CatBoost, and Linear Regression were considered. Linear Regression was removed because it produced high errors and could not model the non-linear structure of real estate prices well enough. Later, RandomForest and LightGBM were added, and the final structure became a stacking ensemble.

The final system uses:

- XGBoost Regressor
- CatBoost Regressor
- LightGBM Regressor
- RandomForest Regressor
- Ridge Regression Meta Learner

The model is trained on log-transformed sale prices. This helps reduce the negative effect of very expensive properties on the model. After training, model files can be saved in `.pkl` and `.cbm` formats. These files are used by the analysis scripts and by the Streamlit interface.

---

## 🧹 Data Collection and Cleaning

The data was scraped from Emlakjet sale listings. Selenium was used for browser automation. Instead of using a single long-running scraper, the scraping process was divided by city and district groups. This reduced total scraping time and made the system more resistant to failures.

Main data cleaning and preprocessing operations include:

- Converting sale price strings into numeric TL values
- Converting net and gross square meter values into numeric values
- Converting room count values such as `3+1` into model-friendly numeric values
- Removing listings where price could not be extracted correctly
- Fixing cases where the listing title or a rent-related number was accidentally captured as the sale price
- Removing logically incorrect listings where net square meters were larger than gross square meters
- Filtering extremely low or extremely high price-per-square-meter values
- Removing building-type listings that do not represent a single normal housing unit
- Removing shared-deed or similar records when they created different pricing behavior
- Excluding fields such as barter status and usage status when they were missing in many listings or reduced model performance
- Removing direct price-like fields such as average sale price, estimated rent return, or outputs from another model
- Checking duplicate, incomplete, and inconsistent records

These cleaning rules are mainly applied inside the training code. This means every time the model is retrained, the same cleaning logic is applied again.

---

## 🔒 Leakage Control

One of the most important risks in real estate price prediction is data leakage. A model may look successful if it receives information that directly or indirectly contains the target price. In earlier experiments, the project achieved lower MAE values, but some of those results were not reliable because the model was learning price-related shortcuts.

In the final version:

- Direct target-related fields are removed.
- Average sale price, estimated rent, and similar model-generated or price-like fields are not used.
- Target encoding is handled with an OOF/CV-style approach to reduce train-test leakage.
- Price-per-square-meter style information is controlled so that the model does not simply copy the listing price.
- Fixed cleaning thresholds are preferred instead of test-data-aware quantile thresholds.

As a result, the final error rate may look higher than some earlier experiments, but the model is more honest, more explainable, and more suitable for real interface usage.

---

## 🏘️ Demographic Data and Neighbourhood Matching

The project does not use only the physical features of the house. It also uses neighbourhood-level demographic information. The user does not manually enter these demographic values in the interface. Instead, when the user selects a city, district, and neighbourhood, the system automatically finds the related demographic values from the CSV data and adds them to the prediction input.

Examples of demographic features include:

- Total population
- Education level
- Average age
- Marital status ratio
- Socioeconomic status

This allows the model to make predictions not only based on the property itself, but also based on the social and demographic characteristics of the neighbourhood.

---

## 🖥️ Streamlit Interface

The user interface is implemented in `app.py` using Streamlit. The interface allows the user to enter or select property information such as city, district, neighbourhood, net/gross square meters, room count, building age, floor information, bathroom count, heating type, deed status, and listing features.

The interface performs the following operations:

- Loads the trained ensemble model
- Reads city, district, and neighbourhood options from the CSV files
- Automatically matches demographic data after neighbourhood selection
- Converts user inputs into the format expected by the model
- Produces an estimated sale price
- Shows an approximate error range
- Warns the user that the result is an AI-based prediction, not a guaranteed market price

The interface requires the final model file named `emlak_fiyat_model_ensemble_xgb_cat_3sehir.pkl` to exist in the project directory. If this file is not included in the zip because of file size, run `train_model.py` first to generate it.

---

## 📁 Project Structure

```text
capstone/
│
├── train_model.py
├── app.py
│
├── assets/
│   ├── istanbul.jpg
│   ├── ankara.jpg
│   └── izmir.jpg
│
├── istanbul_merged_all.csv
├── ankara_merged_all.csv
├── izmir_merged_all.csv
│
├── evaluation/
│   ├── scripts/
│   │   ├── evaluate_model.py
│   │   ├── generate_performance_charts.py
│   │   ├── generate_diagnostic_charts.py
│   │   ├── generate_flowcharts.py
│   │   └── data_quality_mae_analysis.py
│   └── outputs/
│       ├── analysis_outputs/
│       ├── performance_charts/
│       ├── diagnostic_charts/
│       ├── flowcharts/
│       └── data_quality/
│
├── data_collection/
│   ├── merge_city_csvs.py
│   ├── istanbul/
│   │   ├── code/
│   │   └── csv/
│   ├── ankara/
│   │   ├── code/
│   │   └── csv/
│   └── izmir/
│       ├── code/
│       └── csv/
│
├── requirements.txt
└── README.md
```

Model files that may be generated after training:

```text
emlak_fiyat_model_ensemble_xgb_cat_3sehir.pkl
model_xgb_pipeline.pkl
model_catboost.cbm
```

These model files can be large, so they may not be included in the uploaded zip file. The Streamlit interface and evaluation scripts require the final `.pkl` model file to be present in the project directory.

---

## 🚀 Installation and Usage

### 1. Create a virtual environment

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

macOS / Linux:

```bash
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Train the model

> **Important:** The training script is configured to use a GPU by default (`task_type="GPU"` for CatBoost and `device="gpu"` for LightGBM). Ensure you have a compatible NVIDIA GPU and proper CUDA drivers installed before running the script.

```bash
python train_model.py
```

This script reads the city CSV files, applies cleaning and feature engineering, trains the models, builds the ensemble, and saves the final model as a `.pkl` file.

### 4. Run model evaluation

```bash
python evaluation/scripts/evaluate_model.py
```

This script generates prediction outputs on the test set and writes city, district, neighbourhood, price segment, square-meter segment, deed status, and property type error analysis files into the `analysis_outputs/` directory.

### 5. Generate charts

```bash
python evaluation/scripts/generate_performance_charts.py
python evaluation/scripts/generate_diagnostic_charts.py
python evaluation/scripts/generate_flowcharts.py
```

> **Note:** The feature importance chart (`06_feature_importance.png`) requires the trained `.pkl` model file. If the model file is not included due to size limits, run `train_model.py` first to generate it.

### 6. Launch the web interface

```bash
streamlit run app.py
```

After the interface opens, the user can enter property information and receive an estimated sale price.

---

## 🔍 Data Quality and MAE Risk Analysis

The project includes a pre-training data quality analysis script:

```bash
python evaluation/scripts/data_quality_mae_analysis.py
```

This script does not train or evaluate the model. It analyzes raw city CSV files to detect suspicious listings, outliers, duplicate candidates, high-variance districts, and filtering scenarios that may affect MAE.

Outputs are saved under `evaluation/outputs/data_quality/`:

- `data_quality_report.txt` — Full terminal output of the analysis
- `data_quality_summary.csv` — Key metrics summary table
- `high_risk_districts.csv` — Districts with highest estimated MAE contribution
- `outlier_summary_by_district.csv` — IQR-based outlier counts per district
- `suspicious_listing_patterns.csv` — Counts of suspicious listing patterns
- `data_quality_notes.md` — Explanatory notes about the analysis

---

## 📈 Analysis and Chart Outputs

The project does not only report one general MAE value. It also analyzes where the model makes larger errors. These analyses helped identify incorrect price extraction, unsuitable building-type listings, net/gross square-meter logic errors, and problematic segments.

`evaluation/scripts/evaluate_model.py` can generate outputs to `evaluation/outputs/analysis_outputs/` such as:

- City-level MAE performance
- District-level worst error analysis
- Neighbourhood-level worst error analysis
- Price segment error analysis
- Square-meter segment error analysis
- Deed status error analysis
- Property type error analysis
- Full test-set predictions
- Highest absolute and percentage error listings

The chart files are used to explain the project more clearly in reports and presentations.

---

## ⚠️ Important Notes

- This project is designed for Istanbul, Ankara, and Izmir, not for all of Turkey.
- Expanding the project to all of Turkey would require enough clean listings for every city, district, and neighbourhood.
- Some neighbourhoods have fewer listings, so the model may produce higher errors in those areas.
- Listing prices are entered subjectively by users, so they may differ from real market value.
- A lower error rate is not always better if it comes from leakage.
- The final model focuses on realistic and leakage-reduced prediction, not only on lowering MAE artificially.

---

## 🛠️ Technologies Used

| Area | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | pandas, NumPy |
| Machine Learning | scikit-learn, XGBoost, CatBoost, LightGBM, RandomForest, Ridge |
| Web Interface | Streamlit |
| Web Scraping | Selenium, webdriver-manager |
| Visualization | Matplotlib |
| Model Serialization | joblib, CatBoost model save |

---

## 📌 Strengths of the Project

- Covers three major cities instead of only a small district.
- Includes data collection, training, analysis, charts, and a usable interface.
- Identifies and reduces leakage risks.
- Uses neighbourhood-level demographic data in predictions.
- Includes analysis scripts that show where the model makes larger errors.
- Provides a Streamlit interface for real-time usage.
- Was developed step by step from small experiments into a larger capstone system.

---

## 👤 Developers

**Muhammed Yakup Karlıoğlu**  
**Yaren Demirol**  
**Gonca Yıldız**  
Computer Engineering — Capstone Project
