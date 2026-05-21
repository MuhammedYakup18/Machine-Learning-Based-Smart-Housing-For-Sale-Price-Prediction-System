# Data Quality Analysis Notes

This file summarizes the purpose of `data_quality_mae_analysis.py`.

The script does **not** train or evaluate the final model. Instead, it analyzes raw city-level CSV files before training to detect possible data quality problems that may increase MAE.

## Main Findings

- The raw dataset contains **18,695** listings across 3 cities.
- After quality filters, **16,478** listings remain for this exploratory analysis.
- High price/m² listings are mostly concentrated in Istanbul and Izmir.
- Luxury and heterogeneous districts such as Beykoz, Sarıyer, Bakırköy, Çeşme and Urla are expected to contribute more to MAE.
- Potential duplicate listings (2,544) and rounded prices (7,956) are detected but not automatically removed without URL-level verification.
- IQR-based outlier analysis found 381 outlier listings across districts.
- These findings help justify preprocessing decisions and future improvement directions.

## Relationship to Training Pipeline

> **Important:** This script applies its own set of exploratory filters which do not exactly reproduce the final training dataset. The exact training/evaluation pipeline is implemented in `train_model.py` and `evaluate_model.py`.

## Output Files

| File | Description |
|---|---|
| `data_quality_report.txt` | Full terminal output of the analysis |
| `data_quality_summary.csv` | Key metrics summary table |
| `high_risk_districts.csv` | Districts with highest estimated MAE contribution |
| `outlier_summary_by_district.csv` | IQR-based outlier counts per district |
| `suspicious_listing_patterns.csv` | Counts of suspicious listing patterns |
