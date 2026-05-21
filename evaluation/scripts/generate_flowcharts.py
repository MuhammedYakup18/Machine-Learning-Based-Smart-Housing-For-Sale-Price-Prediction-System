# generate_flowcharts.py — Professional pipeline flowcharts for thesis
# Outputs 7 diagrams to flowcharts/

import os, warnings
os.environ["OMP_NUM_THREADS"] = "1"
warnings.filterwarnings("ignore")
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.patches as mpatches

EVAL_OUT = Path(__file__).resolve().parent.parent / "outputs"
OUT = EVAL_OUT / "flowcharts"
OUT.mkdir(parents=True, exist_ok=True)

# ── Theme ──
BG = "#1a1a2e"; BG2 = "#16213e"
plt.rcParams.update({"figure.facecolor": BG, "text.color": "#e0e0e0"})
# Colors
C = {"blue":"#4FC3F7","orange":"#FF7043","green":"#66BB6A","purple":"#AB47BC",
     "gold":"#FFD54F","cyan":"#00BCD4","pink":"#F06292","teal":"#26A69A",
     "red":"#EF5350","lime":"#C6FF00","amber":"#FFB300","indigo":"#5C6BC0"}

def save(fig, name):
    fig.savefig(OUT/name, dpi=250, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig); print(f"  [OK] {name}")

def draw_box(ax, x, y, w, h, title, detail, color, fs_t=11, fs_d=8):
    box = FancyBboxPatch((x-w/2, y-h/2), w, h, boxstyle="round,pad=0.03,rounding_size=0.08",
                         facecolor=color+"22", edgecolor=color, linewidth=2.5)
    ax.add_patch(box)
    ax.text(x, y + h*0.18, title, ha="center", va="center", fontsize=fs_t,
            fontweight="bold", color=color)
    if detail:
        ax.text(x, y - h*0.15, detail, ha="center", va="center", fontsize=fs_d,
                color="#cccccc", linespacing=1.3)

def arrow_h(ax, x1, y1, x2, y2, color="#FFD54F"):
    ax.annotate("", xy=(x2,y2), xytext=(x1,y1),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=2.5, mutation_scale=18))

def arrow_v(ax, x1, y1, x2, y2, color="#FFD54F"):
    ax.annotate("", xy=(x2,y2), xytext=(x1,y1),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=2.5, mutation_scale=18))

# ═══════════════════════════════════════════════════
# 1. MASTER PIPELINE OVERVIEW
# ═══════════════════════════════════════════════════
def chart_master():
    steps = [
        ("1. Problem\nDefinition", "Housing price prediction\n3 major cities", C["gold"]),
        ("2. Web\nScraping", "~20K listings\nSelenium + BS4", C["blue"]),
        ("3. Data\nCleaning", "Outlier removal\nType parsing\nDeduplication", C["orange"]),
        ("4. Feature\nEngineering", "50+ features\nDemographics\nKeyword flags", C["green"]),
        ("5. Model\nTraining", "4 base learners\nLog-target\nHyperparameter tuning", C["purple"]),
        ("6. Stacking\nEnsemble", "Ridge meta-learner\nOOF predictions\nBias correction", C["cyan"]),
        ("7. Evaluation\n& Analysis", "MAE / RMSE / R²\nPer-city analysis\n39 charts", C["pink"]),
        ("8. Streamlit\nWeb UI", "Real-time prediction\nError margin\nDemographic lookup", C["teal"]),
    ]
    fig, ax = plt.subplots(figsize=(22, 5))
    ax.set_xlim(-0.5, len(steps)*2.6); ax.set_ylim(-0.5, 3.5); ax.axis("off")
    for i, (t, d, c) in enumerate(steps):
        x = i * 2.6 + 1.0
        draw_box(ax, x, 1.5, 2.1, 2.2, t, d, c, fs_t=12, fs_d=9)
        if i < len(steps)-1:
            arrow_h(ax, x+1.05, 1.5, x+1.55, 1.5)
    fig.suptitle("Machine Learning Based Smart Housing Price Prediction System — Full Pipeline",
                 fontsize=16, fontweight="bold", color=C["gold"], y=1.0)
    fig.tight_layout(); save(fig, "01_master_pipeline_overview.png")

# ═══════════════════════════════════════════════════
# 2. WEB SCRAPING DETAIL
# ═══════════════════════════════════════════════════
def chart_scraping():
    fig, ax = plt.subplots(figsize=(18, 10))
    ax.set_xlim(0, 18); ax.set_ylim(0, 10); ax.axis("off")
    # Title
    ax.text(9, 9.5, "Web Scraping Pipeline — Detailed Flow", fontsize=16,
            fontweight="bold", color=C["gold"], ha="center")
    # Phase 1: Link collection
    draw_box(ax, 3, 7.5, 4.5, 1.4, "Phase 1: Link Collection",
             "Selenium WebDriver → emlakjet.com\nNavigate listing pages (pagination)\nExtract listing URLs", C["blue"])
    # Phase 2: Detail scraping
    draw_box(ax, 9, 7.5, 4.5, 1.4, "Phase 2: Detail Scraping",
             "Visit each listing URL\nSkip already processed URLs\nExtract 30+ raw fields → city CSV parts", C["cyan"])
    # Phase 3: City merge
    draw_box(ax, 15, 7.5, 4.5, 1.4, "Phase 3: City Merge",
             "merge_data.py\nCombine city batches\n→ istanbul/ankara/izmir_merged_all.csv", C["green"])
    arrow_h(ax, 5.25, 7.5, 6.75, 7.5)
    arrow_h(ax, 11.25, 7.5, 12.75, 7.5)

    # Detail boxes below
    fields = [
        ("Price & Location", "Fiyat (TL)\nİl / İlçe / Mahalle\nLokasyon string", C["orange"], 2.5),
        ("Physical Specs", "Net m² / Brüt m²\nOda Sayısı / Banyo\nBina Yaşı / Kat", C["purple"], 6.5),
        ("Property Info", "Tipi (Daire/Villa/...)\nIsıtma Tipi\nTapu Durumu", C["pink"], 10.5),
        ("Extras & Text", "İlan Özellikleri\nBaşlık / Açıklama\nKredi / Site içinde", C["teal"], 14.5),
    ]
    for title, detail, color, x in fields:
        draw_box(ax, x, 4.5, 3.5, 1.6, title, detail, color)
    ax.text(9, 5.8, "Extracted Fields per Listing", fontsize=13, fontweight="bold",
            color="#aaa", ha="center")
    for x in [2.5, 6.5, 10.5, 14.5]:
        arrow_v(ax, x, 6.8, x, 5.4)

    # Cities
    cities = [("Istanbul", "~10,874 listings\n8 scraping parts", C["blue"], 3),
              ("Ankara", "~4,137 listings\n5 scraping parts", C["orange"], 9),
              ("Izmir", "~3,684 listings\n3 scraping parts", C["green"], 15)]
    for name, det, col, x in cities:
        draw_box(ax, x, 2, 4, 1.2, name, det, col)
    ax.text(9, 3.0, "Data Sources (3 Cities)", fontsize=13, fontweight="bold",
            color="#aaa", ha="center")

    # Total
    draw_box(ax, 9, 0.5, 6, 0.8, "Total: ~18,695 Raw Listings → CSV Files", "", C["gold"], fs_t=13)
    for x in [3, 9, 15]:
        arrow_v(ax, x, 1.4, 9 + (x-9)*0.3, 0.9)

    fig.tight_layout(); save(fig, "02_web_scraping_flowchart.png")

# ═══════════════════════════════════════════════════
# 3. DATA PREPROCESSING
# ═══════════════════════════════════════════════════
def chart_preprocessing():
    fig, ax = plt.subplots(figsize=(16, 12))
    ax.set_xlim(0, 16); ax.set_ylim(0, 12); ax.axis("off")
    ax.text(8, 11.5, "Data Cleaning & Preprocessing Pipeline", fontsize=16,
            fontweight="bold", color=C["gold"], ha="center")

    steps = [
        (8, 10.2, "Raw Data Input", "18,695 listings\n3 city CSV files", C["blue"]),
        (8, 8.5, "Step 1: Type Parsing", "Price → numeric (TL)\nm² → float\nOda Sayısı → integer\nKat → ordinal encoding", C["orange"]),
        (8, 6.5, "Step 2: Invalid Removal", "Remove invalid property types\nRemove shared deed listings\nRemove net/gross m² inconsistencies", C["red"]),
        (8, 4.5, "Step 3: Missing Data", "Drop rows with missing price\nDrop rows with missing m²\nImpute remaining numerics", C["purple"]),
        (8, 2.5, "Step 4: Outlier Filtering", "Max price cap: 55M TL\nMax Net m²: 1,000\nIQR-based filtering", C["pink"]),
        (8, 0.7, "Clean Dataset: 16,216 Listings", "Ready for feature engineering", C["green"]),
    ]
    for x, y, t, d, c in steps:
        draw_box(ax, x, y, 7, 1.3, t, d, c, fs_t=12, fs_d=9)
    for i in range(len(steps)-1):
        arrow_v(ax, 8, steps[i][1]-0.65, 8, steps[i+1][1]+0.65)

    # Side annotations
    ax.text(13.5, 8.5, "parse_price_series()\nextract_number_series()\noda_total()",
            fontsize=8, color="#888", ha="center", style="italic",
            bbox=dict(boxstyle="round", facecolor=BG2, edgecolor="#444"))
    ax.text(13.5, 6.5, "Bina type\nHisseli Tapu\nm² inconsistency",
            fontsize=8, color="#888", ha="center", style="italic",
            bbox=dict(boxstyle="round", facecolor=BG2, edgecolor="#444"))
    ax.text(13.5, 2.5, "remove_outliers()\nmax_price=55M\nmax_net_m2=1000",
            fontsize=8, color="#888", ha="center", style="italic",
            bbox=dict(boxstyle="round", facecolor=BG2, edgecolor="#444"))

    fig.tight_layout(); save(fig, "03_data_preprocessing_flowchart.png")

# ═══════════════════════════════════════════════════
# 4. FEATURE ENGINEERING
# ═══════════════════════════════════════════════════
def chart_features():
    fig, ax = plt.subplots(figsize=(18, 11))
    ax.set_xlim(0, 18); ax.set_ylim(0, 11); ax.axis("off")
    ax.text(9, 10.5, "Feature Engineering Pipeline — 50+ Features", fontsize=16,
            fontweight="bold", color=C["gold"], ha="center")

    # Input
    draw_box(ax, 9, 9.2, 5, 0.9, "Clean Dataset (16,216 × 28 raw columns)", "", C["blue"], fs_t=12)
    arrow_v(ax, 9, 8.75, 9, 8.3)

    # 4 branches
    cats = [
        ("Numerical\nFeatures", "Net_m2, Brut_m2\nOda_sayi, Banyo_sayi\nBina_yas_yil\nBina_kat_sayisi\nKat_ordinal", C["cyan"], 2.5),
        ("Keyword\nFlags (12)", "kw_deniz_manzarasi\nkw_denize_yakin\nkw_metroya_yakin\nkw_guney_cephe\nkw_luks, kw_rezidans\n(from title/desc text)", C["orange"], 7),
        ("Demographic\nFeatures (5)", "Demo_Toplam_Nufus_num\nDemo_Egitim_Durumu_pct\nDemo_Ortalama_Yas_num\nDemo_Medeni_Hal_pct\nDemo_Sosyo_Ekonomik_Statu", C["green"], 11.5),
        ("Encoded\nFeatures", "Target Encoding (OOF)\n  → Il, Ilce, Mahalle\nOne-Hot Encoding\n  → Tipi, Isitma, Tapu\nFiyat_m2 (leakage-free)", C["purple"], 16),
    ]
    for t, d, c, x in cats:
        draw_box(ax, x, 6.5, 3.8, 2.8, t, d, c, fs_t=11, fs_d=8)
        arrow_v(ax, x, 8.75, x, 7.9)

    # Interaction features
    arrow_v(ax, 2.5, 5.1, 5, 4.0)
    arrow_v(ax, 7, 5.1, 7, 4.0)
    arrow_v(ax, 11.5, 5.1, 9, 4.0)
    arrow_v(ax, 16, 5.1, 13, 4.0)

    draw_box(ax, 9, 3.3, 10, 1.2, "Interaction Features",
             "log_m2_x_fiyat_m2 · Oda_x_m2 · Bina_yas_x_m2 · brut_minus_net · log_brut_m2 · m2_kategori", C["pink"], fs_t=12)

    arrow_v(ax, 9, 2.7, 9, 2.0)
    draw_box(ax, 9, 1.3, 10, 1.0, "Final Feature Matrix: X (16,216 × 50+ features) + y (log price)",
             "", C["gold"], fs_t=12)

    # Side note
    ax.text(1, 1.3, "Target:\nlog(Fiyat_TL)\nBias correction\napplied at\ninference", fontsize=9,
            color="#888", ha="center", style="italic",
            bbox=dict(boxstyle="round", facecolor=BG2, edgecolor="#444"))

    fig.tight_layout(); save(fig, "04_feature_engineering_flowchart.png")

# ═══════════════════════════════════════════════════
# 5. MODEL TRAINING & ENSEMBLE
# ═══════════════════════════════════════════════════
def chart_model():
    fig, ax = plt.subplots(figsize=(18, 12))
    ax.set_xlim(0, 18); ax.set_ylim(0, 12); ax.axis("off")
    ax.text(9, 11.5, "Model Training & Stacking Ensemble Architecture", fontsize=16,
            fontweight="bold", color=C["gold"], ha="center")

    # Data split
    draw_box(ax, 9, 10.2, 6, 0.9, "Stratified Train/Test Split (80/20 by city)", "", C["blue"], fs_t=12)
    draw_box(ax, 4, 8.8, 4, 0.8, "Train: 12,972 listings", "", C["green"])
    draw_box(ax, 14, 8.8, 4, 0.8, "Test: 3,244 listings", "", C["red"])
    arrow_v(ax, 7, 9.75, 4, 9.2); arrow_v(ax, 11, 9.75, 14, 9.2)

    # 4 models
    models = [
        ("XGBoost", "RandomizedSearchCV\nn_estimators, max_depth\nlearning_rate, subsample\ncolsample_bytree", C["blue"], 2.5),
        ("CatBoost", "iterations=3000\ndepth, l2_leaf_reg\nlearning_rate\nrandom_strength", C["orange"], 7),
        ("LightGBM", "n_estimators, num_leaves\nmax_depth, min_child\nsubsample\ncolsample_bytree", C["green"], 11.5),
        ("RandomForest", "n_estimators=500\nmax_depth, min_samples\nmax_features\nbootstrap=True", C["purple"], 16),
    ]
    for t, d, c, x in models:
        draw_box(ax, x, 6.5, 3.5, 2.5, t, d, c)
        arrow_v(ax, x, 8.4, x, 7.75)

    # OOF predictions
    ax.text(9, 5.0, "Out-of-Fold (OOF) Predictions on Training Set", fontsize=12,
            fontweight="bold", color=C["cyan"], ha="center")
    for x in [2.5, 7, 11.5, 16]:
        arrow_v(ax, x, 5.25, x, 4.6)

    # Meta features
    draw_box(ax, 9, 4.0, 14, 0.9, "Meta-Feature Matrix: [OOF_XGB | OOF_Cat | OOF_LGB | OOF_RF]  (12,972 × 4)",
             "", C["cyan"], fs_t=11)
    arrow_v(ax, 9, 3.55, 9, 3.0)

    # Ridge
    draw_box(ax, 9, 2.3, 6, 1.0, "Ridge Meta-Learner", "Learns optimal model weights\nα = 1.0, fit_intercept=True", C["gold"])
    arrow_v(ax, 9, 1.8, 9, 1.3)

    # Final
    draw_box(ax, 9, 0.7, 8, 0.8, "Stacking Ensemble Final Model → .pkl",
             "", C["pink"], fs_t=13)

    # Blending comparison
    draw_box(ax, 16, 2.3, 3, 1.0, "Blending\n(Comparison)", "Simple weighted avg\nα=0.3 XGB + 0.3 Cat\n+ 0.2 LGB + 0.2 RF", C["teal"])

    fig.tight_layout(); save(fig, "05_model_training_flowchart.png")

# ═══════════════════════════════════════════════════
# 6. EVALUATION & ANALYSIS
# ═══════════════════════════════════════════════════
def chart_evaluation():
    fig, ax = plt.subplots(figsize=(16, 11))
    ax.set_xlim(0, 16); ax.set_ylim(0, 11); ax.axis("off")
    ax.text(8, 10.5, "Evaluation & Analysis Pipeline", fontsize=16,
            fontweight="bold", color=C["gold"], ha="center")

    draw_box(ax, 8, 9.3, 5, 0.9, "Test Set Predictions (3,244 listings)", "", C["blue"], fs_t=12)
    arrow_v(ax, 8, 8.85, 8, 8.3)

    # Metrics
    draw_box(ax, 4, 7.3, 5.5, 1.5, "Global Metrics",
             "MAE: 1,205,594 TL\nMAPE: 15.58%  |  MdAPE: 11.60%\nRMSE: 2,167,608 TL  |  R²: 0.8834", C["green"])
    draw_box(ax, 12, 7.3, 5.5, 1.5, "Segment Analysis",
             "Per-city MAE\nPer-district MAE\nPrice segment MAE\nProperty type MAE", C["orange"])
    arrow_v(ax, 6, 8.85, 4, 8.05); arrow_v(ax, 10, 8.85, 12, 8.05)

    # Analysis outputs
    draw_box(ax, 4, 5.2, 5.5, 1.3, "evaluate_model.py",
             "tum_test_tahminleri.csv\nen_kotu_ilceler_mae.csv\nen_kotu_mahalleler_mae.csv\n11 analysis CSVs", C["purple"])
    draw_box(ax, 12, 5.2, 5.5, 1.3, "generate_performance_charts.py",
             "20 performance charts\nSummary card / Model comparison\nCity analysis / Segments", C["pink"])
    arrow_v(ax, 4, 6.55, 4, 5.85); arrow_v(ax, 12, 6.55, 12, 5.85)

    # Charts2
    draw_box(ax, 4, 3.2, 5.5, 1.3, "generate_diagnostic_charts.py",
             "19 diagnostic charts\nActual vs Predicted / Residuals\nCorrelation / Heatmap / Tables", C["cyan"])
    draw_box(ax, 12, 3.2, 5.5, 1.3, "generate_flowcharts.py",
             "7 pipeline flowcharts\nMaster overview\nDetailed sub-processes", C["teal"])
    arrow_v(ax, 4, 4.55, 4, 3.85); arrow_v(ax, 12, 4.55, 12, 3.85)

    # Total
    draw_box(ax, 8, 1.3, 10, 1.0, "Total Output: 11 CSVs + up to 39 Charts + 7 Flowcharts",
             "Complete thesis-ready visualization suite", C["gold"], fs_t=13)
    arrow_v(ax, 4, 2.55, 6, 1.8); arrow_v(ax, 12, 2.55, 10, 1.8)

    fig.tight_layout(); save(fig, "06_evaluation_flowchart.png")

# ═══════════════════════════════════════════════════
# 7. STREAMLIT UI INFERENCE
# ═══════════════════════════════════════════════════
def chart_streamlit():
    fig, ax = plt.subplots(figsize=(16, 11))
    ax.set_xlim(0, 16); ax.set_ylim(0, 11); ax.axis("off")
    ax.text(8, 10.5, "Streamlit Web UI — Inference Pipeline", fontsize=16,
            fontweight="bold", color=C["gold"], ha="center")

    steps = [
        (8, 9.2, "User Input Form", "City, District, Neighborhood\nNet/Brüt m², Rooms, Bathrooms\nBuilding Age, Floor, Heating\nDeed Status, Credit, Site", C["blue"]),
        (8, 7.0, "Feature Builder", "Canonicalize categories (fuzzy match)\nAuto-lookup demographics (Il→Ilce→Mahalle)\nCompute Fiyat_m2 (median from CSV)\nGenerate keyword flags", C["orange"]),
        (8, 4.8, "Model Inference", "Load ensemble .pkl (joblib)\nPreprocessor: impute + OHE + scale\nBase model predictions → Ridge meta-learner\nexp(log_pred) × bias_correction", C["purple"]),
        (8, 2.6, "Result Display", "Predicted Price (TL)\nError Margin: ±15.83% band\nLow – High range\nConfidence visualization", C["green"]),
    ]
    for x, y, t, d, c in steps:
        draw_box(ax, x, y, 8, 1.6, t, d, c, fs_t=13, fs_d=9)
    for i in range(len(steps)-1):
        arrow_v(ax, 8, steps[i][1]-0.8, 8, steps[i+1][1]+0.8)

    # Side: data sources
    draw_box(ax, 14, 7.0, 3.5, 1.4, "Data Sources",
             "istanbul_merged_all.csv\nankara_merged_all.csv\nizmir_merged_all.csv\n(demographic lookup)", C["teal"])
    arrow_h(ax, 12.25, 7.0, 12, 7.0)

    draw_box(ax, 14, 4.8, 3.5, 1.0, "Model File",
             "emlak_fiyat_model_\nensemble_xgb_cat_\n3sehir.pkl", C["pink"])
    arrow_h(ax, 12.25, 4.8, 12, 4.8)

    # Bottom
    draw_box(ax, 8, 0.8, 10, 0.8, "streamlit run app.py → localhost:8501",
             "", C["gold"], fs_t=13)
    arrow_v(ax, 8, 1.8, 8, 1.2)

    fig.tight_layout(); save(fig, "07_streamlit_inference_flowchart.png")


# ═══════════════════════════════════════════════════
def main():
    print("="*60)
    print("  FLOWCHART GENERATOR — flowcharts/ (7 diagrams)")
    print("="*60)
    for old in OUT.glob("*.png"): old.unlink()
    chart_master()
    chart_scraping()
    chart_preprocessing()
    chart_features()
    chart_model()
    chart_evaluation()
    chart_streamlit()
    n = len(list(OUT.glob("*.png")))
    print(f"\n{'='*60}")
    print(f"  TOTAL {n} FLOWCHARTS GENERATED: {OUT}")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
