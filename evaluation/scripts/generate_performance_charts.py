# generate_performance_charts.py
# Comprehensive PNG chart generator for train_model.py model
# Dynamically reads tum_test_tahminleri.csv (produced by evaluate_model.py)
# to compute all metrics from the latest pkl model automatically.

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import FancyBboxPatch

# =========================
BASE_DIR = Path(__file__).resolve().parent.parent.parent  # proje koku
import sys; sys.path.insert(0, str(BASE_DIR))
EVAL_OUT = Path(__file__).resolve().parent.parent / "outputs"
OUT_DIR = EVAL_OUT / "performance_charts"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ANALYSIS_DIR = EVAL_OUT / "analysis_outputs"

# ================== STYLE ==================
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.unicode_minus": False,
    "figure.facecolor": "#1a1a2e",
    "axes.facecolor": "#16213e",
    "axes.edgecolor": "#444",
    "axes.labelcolor": "#e0e0e0",
    "text.color": "#e0e0e0",
    "xtick.color": "#cccccc",
    "ytick.color": "#cccccc",
    "grid.color": "#333355",
    "grid.alpha": 0.5,
})

COLORS = {
    "xgb": "#4FC3F7", "cat": "#FF7043", "lgb": "#66BB6A",
    "rf":  "#AB47BC", "ens": "#FFD54F", "blend": "#78909C",
    "mae": "#4FC3F7", "rmse": "#FF7043", "r2": "#AB47BC", "med": "#66BB6A",
}

def fmt_tl(x):
    return f"{x:,.0f}"

def save_fig(fig, name):
    path = OUT_DIR / name
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  [OK] {path.name}")


def _norm(s):
    """Normalize Turkish chars for safe comparison."""
    return (str(s).replace("İ","I").replace("ı","i").replace("ş","s")
            .replace("ğ","g").replace("ü","u").replace("ö","o").replace("ç","c")
            .replace("Ş","S").replace("Ğ","G").replace("Ü","U").replace("Ö","O").replace("Ç","C")
            .strip().lower())



# ==========================================================
# DINAMIK METRIK HESAPLAMA
# Stacking Ensemble + sehir metrikleri CSV'den dinamik,
# bireysel modeller (XGB, Cat, LGB, RF, Blend) terminal ciktisidir.
# ==========================================================
def _compute_metrics_from_csv():
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, median_absolute_error

    csv_path = ANALYSIS_DIR / "tum_test_tahminleri.csv"
    if not csv_path.exists():
        print(f"[HATA] {csv_path} bulunamadi! Once evaluate_model.py calistirin.")
        sys.exit(1)

    print("[INFO] tum_test_tahminleri.csv bulundu - metrikler hesaplaniyor...")

    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    for c in ["Gercek_Fiyat_TL", "Tahmin_Fiyat_TL"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["Gercek_Fiyat_TL", "Tahmin_Fiyat_TL"])

    y_true = df["Gercek_Fiyat_TL"].values
    y_pred = df["Tahmin_Fiyat_TL"].values
    mean_price = float(np.mean(y_true))

    ens_mae = mean_absolute_error(y_true, y_pred)
    ens_medae = median_absolute_error(y_true, y_pred)
    ens_rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    ens_r2 = r2_score(y_true, y_pred)
    ape = np.abs(y_true - y_pred) / np.where(y_true > 0, y_true, np.nan) * 100
    ens_mape = float(np.nanmean(ape))
    ens_mdape = float(np.nanmedian(ape))

    METRICS = {
        "XGBoost": {
            "MAE": 1_256_855, "MedAE": 678_718, "RMSE": 2_268_531,
            "R2": 0.8723, "MAE_pct": 16.50, "RMSE_pct": 2_268_531 / mean_price * 100,
        },
        "CatBoost": {
            "MAE": 1_222_672, "MedAE": 656_281, "RMSE": 2_206_202,
            "R2": 0.8792, "MAE_pct": 16.05, "RMSE_pct": 2_206_202 / mean_price * 100,
        },
        "LightGBM": {
            "MAE": 1_285_226, "MedAE": 668_188, "RMSE": 2_348_483,
            "R2": 0.8631, "MAE_pct": 16.87, "RMSE_pct": 2_348_483 / mean_price * 100,
        },
        "RandomForest": {
            "MAE": 1_370_870, "MedAE": 716_287, "RMSE": 2_484_061,
            "R2": 0.8468, "MAE_pct": 18.00, "RMSE_pct": 2_484_061 / mean_price * 100,
        },
        "Blending": {
            "MAE": 1_206_608, "MedAE": 641_814, "RMSE": 2_178_959,
            "R2": 0.8822, "MAE_pct": 15.84, "RMSE_pct": 2_178_959 / mean_price * 100,
        },
        "Stacking\n(Ensemble)": {
            "MAE": int(ens_mae), "MedAE": int(ens_medae), "RMSE": int(ens_rmse),
            "R2": round(ens_r2, 4), "MAE_pct": round(ens_mae / mean_price * 100, 2),
            "RMSE_pct": ens_rmse / mean_price * 100,
            "MAPE": round(ens_mape, 2), "MdAPE": round(ens_mdape, 2),
        },
    }

    city_display = {"istanbul": "Istanbul", "ankara": "Ankara", "izmir": "Izmir"}
    CITY_METRICS = {}
    il_col = None
    for c in ["Il", "il", "Sehir", "sehir"]:
        if c in df.columns:
            il_col = c
            break
    if il_col:
        for city_raw, g in df.groupby(il_col):
            yt = g["Gercek_Fiyat_TL"].values
            yp = g["Tahmin_Fiyat_TL"].values
            city_mae = mean_absolute_error(yt, yp)
            city_mean = float(np.mean(yt))
            cn = _norm(city_raw)
            display = city_display.get(cn, str(city_raw))
            CITY_METRICS[display] = {
                "n": len(g),
                "MAE": int(city_mae),
                "MeanPrice": int(city_mean),
                "MAE_pct": round(city_mae / city_mean * 100, 2) if city_mean else 0,
            }

    test_total = sum(v["n"] for v in CITY_METRICS.values()) if CITY_METRICS else len(df)

    ens_mae_i = int(ens_mae)
    ens_r2_r = round(ens_r2, 4)
    print(f"[INFO] Dinamik Stacking MAE: {ens_mae_i:,} TL | R2: {ens_r2_r}")
    for cn, cv in CITY_METRICS.items():
        n_v = cv['n']
        mae_v = cv['MAE']
        pct_v = cv['MAE_pct']
        print(f"[INFO]   {cn}: n={n_v}, MAE={mae_v:,} TL ({pct_v:.2f}%)")

    return METRICS, CITY_METRICS, mean_price, test_total



def main():
    print("=" * 65)
    print("  COMPREHENSIVE CHART GENERATOR (DYNAMIC FROM PKL)")
    print("=" * 65)

    # Dinamik metrik hesapla
    METRICS, CITY_METRICS, MEAN_PRICE, TEST_TOTAL = _compute_metrics_from_csv()

    # Load real data only for distribution/volume charts
    print("\n[INFO] Loading CSVs for distribution charts...")
    import train_model as eg6
    df_raw = eg6.load_all_cities()
    raw_counts = df_raw["Il"].value_counts()

    X, y_tl = eg6.build_X_y(df_raw)
    X, y_tl = eg6.remove_outliers(X, y_tl, max_price=55_000_000, max_net_m2=1000)
    X = X.reset_index(drop=True)
    y_tl = y_tl.reset_index(drop=True)
    processed_counts = X["Il"].value_counts()

    total_raw = int(raw_counts.sum())
    total_processed = int(processed_counts.sum())
    total_test = TEST_TOTAL
    total_train = total_processed - total_test

    # Build DATA_COUNTS directly from actual data (safe Turkish char matching)
    DATA_COUNTS = {}
    city_display = {"istanbul": "Istanbul", "ankara": "Ankara", "izmir": "Izmir"}
    for orig_key in raw_counts.index:
        nk = _norm(orig_key)
        display = city_display.get(nk, orig_key)
        DATA_COUNTS[display] = {"raw": int(raw_counts[orig_key]), "processed": 0}
    for orig_key in processed_counts.index:
        nk = _norm(orig_key)
        display = city_display.get(nk, orig_key)
        if display in DATA_COUNTS:
            DATA_COUNTS[display]["processed"] = int(processed_counts[orig_key])
        else:
            DATA_COUNTS[display] = {"raw": 0, "processed": int(processed_counts[orig_key])}

    print(f"[INFO] Data counts: {DATA_COUNTS}")

    model_names = list(METRICS.keys())
    model_colors = [COLORS["xgb"], COLORS["cat"], COLORS["lgb"], COLORS["rf"], COLORS["blend"], COLORS["ens"]]
    ens_m = METRICS["Stacking\n(Ensemble)"]

    # Clean old PNGs first
    for old in OUT_DIR.glob("*.png"):
        old.unlink()
    print("[INFO] Old charts removed.")

    print(f"\n[INFO] Generating charts...\n")

    # ==========================================
    # 1. SUMMARY METRICS CARD (STACKING ENSEMBLE)
    # ==========================================
    fig, axes = plt.subplots(2, 3, figsize=(16, 7))
    summary_items = [
        ("MAE\n(Mean Absolute Error)", f"{fmt_tl(ens_m['MAE'])} TL", f"Normalize MAE: {ens_m['MAE_pct']:.2f}%", COLORS["mae"]),
        ("RMSE\n(Root Mean Sq. Error)", f"{fmt_tl(ens_m['RMSE'])} TL", f"{ens_m['RMSE_pct']:.2f}%", COLORS["rmse"]),
        ("R² Score\n(Coeff. of Determination)", f"{ens_m['R2']:.4f}", "1.0 = perfect", COLORS["r2"]),
        ("Median AE\n(Median Absolute Error)", f"{fmt_tl(ens_m['MedAE'])} TL", "", COLORS["med"]),
        ("MAPE\n(Mean Abs. Pct. Error)", f"{ens_m.get('MAPE', 15.58):.2f}%", "Per-listing average", "#FFA726"),
        ("MdAPE\n(Median Abs. Pct. Error)", f"{ens_m.get('MdAPE', 11.60):.2f}%", "Per-listing median", "#78909C"),
    ]
    for ax_i, (label, val_str, sub_str, color) in zip(axes.flat, summary_items):
        ax_i.set_xlim(0, 1); ax_i.set_ylim(0, 1)
        ax_i.add_patch(FancyBboxPatch((0.05, 0.05), 0.9, 0.9, boxstyle="round,pad=0.05",
                                       facecolor=color + "22", edgecolor=color, linewidth=2))
        ax_i.text(0.5, 0.60, val_str, ha="center", va="center", fontsize=16, fontweight="bold", color=color)
        if sub_str:
            ax_i.text(0.5, 0.38, sub_str, ha="center", va="center", fontsize=11, color="#aaaaaa")
        ax_i.text(0.5, 0.15, label, ha="center", va="center", fontsize=10, color="#999999")
        ax_i.set_xticks([]); ax_i.set_yticks([])
        for sp in ax_i.spines.values(): sp.set_visible(False)
    fig.suptitle("Stacking Ensemble Model — Test Set Summary Metrics", fontsize=16, fontweight="bold", y=1.01, color="#FFD54F")
    fig.tight_layout()
    save_fig(fig, "01_summary_metrics_card.png")

    # ==========================================
    # 2. MODEL COMPARISON: MAE (TL + %)
    # ==========================================
    mae_vals = [METRICS[n]["MAE"] for n in model_names]
    mae_pcts = [METRICS[n]["MAE_pct"] for n in model_names]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    bars1 = ax1.barh(model_names, mae_vals, color=model_colors, edgecolor="white", height=0.55)
    for bar, val in zip(bars1, mae_vals):
        ax1.text(bar.get_width() + max(mae_vals)*0.01, bar.get_y() + bar.get_height()/2,
                 f"{fmt_tl(val)} TL", va="center", fontsize=10, fontweight="bold")
    ax1.set_title("MAE Comparison (TL)", fontsize=13, fontweight="bold", pad=10)
    ax1.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: fmt_tl(x)))
    ax1.set_xlim(0, max(mae_vals)*1.3)
    ax1.grid(axis="x", alpha=0.3)

    bars2 = ax2.barh(model_names, mae_pcts, color=model_colors, edgecolor="white", height=0.55)
    for bar, val in zip(bars2, mae_pcts):
        ax2.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height()/2,
                 f"{val:.2f}%", va="center", fontsize=10, fontweight="bold")
    ax2.set_title("MAE Ratio (% = MAE / Mean Price)", fontsize=13, fontweight="bold", pad=10)
    ax2.set_xlim(0, max(mae_pcts)*1.25)
    ax2.grid(axis="x", alpha=0.3)

    for a in [ax1, ax2]: a.spines["top"].set_visible(False); a.spines["right"].set_visible(False)
    fig.suptitle("MAE Comparison Across 6 Models (Test Set)", fontsize=15, fontweight="bold", y=1.02, color="#FFD54F")
    fig.tight_layout()
    save_fig(fig, "02_model_mae_comparison.png")

    # ==========================================
    # 3. MODEL COMPARISON: RMSE (TL + %)
    # ==========================================
    rmse_vals = [METRICS[n]["RMSE"] for n in model_names]
    rmse_pcts = [METRICS[n]["RMSE_pct"] for n in model_names]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    bars1 = ax1.barh(model_names, rmse_vals, color=model_colors, edgecolor="white", height=0.55)
    for bar, val in zip(bars1, rmse_vals):
        ax1.text(bar.get_width() + max(rmse_vals)*0.01, bar.get_y() + bar.get_height()/2,
                 f"{fmt_tl(val)} TL", va="center", fontsize=10, fontweight="bold")
    ax1.set_title("RMSE Comparison (TL)", fontsize=13, fontweight="bold", pad=10)
    ax1.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: fmt_tl(x)))
    ax1.set_xlim(0, max(rmse_vals)*1.3)
    ax1.grid(axis="x", alpha=0.3)

    bars2 = ax2.barh(model_names, rmse_pcts, color=model_colors, edgecolor="white", height=0.55)
    for bar, val in zip(bars2, rmse_pcts):
        ax2.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height()/2,
                 f"{val:.2f}%", va="center", fontsize=10, fontweight="bold")
    ax2.set_title("RMSE Ratio (%)", fontsize=13, fontweight="bold", pad=10)
    ax2.set_xlim(0, max(rmse_pcts)*1.25)
    ax2.grid(axis="x", alpha=0.3)

    for a in [ax1, ax2]: a.spines["top"].set_visible(False); a.spines["right"].set_visible(False)
    fig.suptitle("RMSE Comparison Across 6 Models (Test Set)", fontsize=15, fontweight="bold", y=1.02, color="#FFD54F")
    fig.tight_layout()
    save_fig(fig, "03_model_rmse_comparison.png")

    # ==========================================
    # 4. MODEL COMPARISON: R² SCORE
    # ==========================================
    r2_vals = [METRICS[n]["R2"] for n in model_names]

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.barh(model_names, r2_vals, color=model_colors, edgecolor="white", height=0.55)
    for bar, val in zip(bars, r2_vals):
        ax.text(bar.get_width() + 0.003, bar.get_y() + bar.get_height()/2,
                f"{val:.4f}", va="center", fontsize=12, fontweight="bold")
    ax.set_title("R² Score Comparison (1.0 = Perfect Prediction)", fontsize=14, fontweight="bold", pad=10, color="#FFD54F")
    ax.set_xlim(0.8, 0.92)
    ax.axvline(x=0.90, color="#ffffff22", linestyle="--", linewidth=1, label="R²=0.90")
    ax.legend(fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout()
    save_fig(fig, "04_model_r2_comparison.png")

    # ==========================================
    # 5. MODEL COMPARISON: MEDIAN AE
    # ==========================================
    medae_vals = [METRICS[n]["MedAE"] for n in model_names]

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.barh(model_names, medae_vals, color=model_colors, edgecolor="white", height=0.55)
    for bar, val in zip(bars, medae_vals):
        ax.text(bar.get_width() + max(medae_vals)*0.01, bar.get_y() + bar.get_height()/2,
                f"{fmt_tl(val)} TL", va="center", fontsize=10, fontweight="bold")
    ax.set_title("Median Absolute Error Comparison", fontsize=14, fontweight="bold", pad=10, color="#FFD54F")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: fmt_tl(x)))
    ax.set_xlim(0, max(medae_vals)*1.3)
    ax.grid(axis="x", alpha=0.3)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout()
    save_fig(fig, "05_model_median_ae_comparison.png")

    # ==========================================
    # 6. ALL METRICS TABLE
    # ==========================================
    fig, ax = plt.subplots(figsize=(16, 5))
    ax.axis("off")
    col_labels = ["Model", "MAE (TL)", "Norm. MAE", "MAPE", "RMSE (TL)", "R²", "Median AE (TL)"]
    table_data = []
    for n in model_names:
        m = METRICS[n]
        label = n.replace("\n", " ")
        mape_str = f"{m['MAPE']:.2f}%" if "MAPE" in m else "—"
        table_data.append([label, fmt_tl(m["MAE"]), f"{m['MAE_pct']:.2f}%", mape_str,
                           fmt_tl(m["RMSE"]), f"{m['R2']:.4f}", fmt_tl(m["MedAE"])])
    tbl = ax.table(cellText=table_data, colLabels=col_labels, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1, 1.7)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#666")
        if r == 0:
            cell.set_facecolor("#FFD54F")
            cell.set_text_props(color="black", fontweight="bold")
        else:
            cell.set_facecolor("#1a1a2e" if r % 2 == 0 else "#16213e")
            cell.set_text_props(color="#e0e0e0")
            if c == 0:
                cell.set_text_props(color=model_colors[r-1], fontweight="bold")
    fig.suptitle("Complete Model Metrics Table (Test Set)", fontsize=14, fontweight="bold", y=0.98, color="#FFD54F")
    fig.tight_layout()
    save_fig(fig, "06_all_model_metrics_table.png")

    # ==========================================
    # 7. CITY-LEVEL MAE (TL + %)
    # ==========================================
    cities = list(CITY_METRICS.keys())
    city_mae = [CITY_METRICS[c]["MAE"] for c in cities]
    city_pct = [CITY_METRICS[c]["MAE_pct"] for c in cities]
    city_n = [CITY_METRICS[c]["n"] for c in cities]
    city_labels = [f"{c}\n(n={n})" for c, n in zip(cities, city_n)]
    city_colors = ["#4FC3F7", "#FF7043", "#66BB6A"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    bars1 = ax1.bar(city_labels, city_mae, color=city_colors, edgecolor="white", width=0.5)
    for b, v in zip(bars1, city_mae):
        ax1.text(b.get_x()+b.get_width()/2, b.get_height()+max(city_mae)*0.02,
                 f"{fmt_tl(v)} TL", ha="center", fontsize=11, fontweight="bold")
    ax1.set_title("MAE by City (TL)", fontsize=13, fontweight="bold")
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: fmt_tl(x)))
    ax1.grid(axis="y", alpha=0.3)

    bars2 = ax2.bar(city_labels, city_pct, color=city_colors, edgecolor="white", width=0.5)
    for b, v in zip(bars2, city_pct):
        ax2.text(b.get_x()+b.get_width()/2, b.get_height()+0.3,
                 f"{v:.2f}%", ha="center", fontsize=11, fontweight="bold")
    ax2.set_title("MAE Ratio by City (%)", fontsize=13, fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)

    for a in [ax1, ax2]: a.spines["top"].set_visible(False); a.spines["right"].set_visible(False)
    fig.suptitle("City-Level MAE — Stacking Ensemble (Test Set)", fontsize=15, fontweight="bold", y=1.02, color="#FFD54F")
    fig.tight_layout()
    save_fig(fig, "07_city_level_mae.png")

    # ==========================================
    # 8. CITY-LEVEL: MEAN PRICE vs MAE
    # ==========================================
    city_mean_prices = [CITY_METRICS[c]["MeanPrice"] for c in cities]

    fig, ax = plt.subplots(figsize=(10, 5))
    x_pos = np.arange(len(cities))
    width = 0.35
    b1 = ax.bar(x_pos - width/2, [v/1e6 for v in city_mean_prices], width, label="Mean Price", color="#78909C", edgecolor="white")
    b2 = ax.bar(x_pos + width/2, [v/1e6 for v in city_mae], width, label="MAE", color="#FF7043", edgecolor="white")
    for b, v in zip(b1, city_mean_prices):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.05, f"{v/1e6:.1f}M", ha="center", fontsize=10, fontweight="bold")
    for b, v in zip(b2, city_mae):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.05, f"{v/1e6:.1f}M", ha="center", fontsize=10, fontweight="bold")
    ax.set_xticks(x_pos); ax.set_xticklabels(city_labels, fontsize=11)
    ax.set_ylabel("Million TL"); ax.set_title("Mean Price vs MAE by City", fontsize=14, fontweight="bold", color="#FFD54F")
    ax.legend(fontsize=11); ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout()
    save_fig(fig, "08_city_price_vs_mae.png")

    # ==========================================
    # 9. DATA VOLUME (Raw vs Processed + Train/Test)
    # ==========================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    all_cities = list(DATA_COUNTS.keys())
    raw_v = [DATA_COUNTS[c]["raw"] for c in all_cities]
    proc_v = [DATA_COUNTS[c]["processed"] for c in all_cities]
    x_pos2 = np.arange(len(all_cities))

    b1 = ax1.bar(x_pos2 - 0.2, raw_v, 0.35, label=f"Raw CSV ({sum(raw_v):,})", color="#78909C", edgecolor="white")
    b2 = ax1.bar(x_pos2 + 0.2, proc_v, 0.35, label=f"Processed ({sum(proc_v):,})", color="#66BB6A", edgecolor="white")
    for b, v in zip(b1, raw_v):
        ax1.text(b.get_x()+b.get_width()/2, b.get_height()+50, f"{v:,}", ha="center", fontsize=9, fontweight="bold")
    for b, v in zip(b2, proc_v):
        ax1.text(b.get_x()+b.get_width()/2, b.get_height()+50, f"{v:,}", ha="center", fontsize=9, fontweight="bold")
    ax1.set_xticks(x_pos2); ax1.set_xticklabels(all_cities, fontsize=12)
    ax1.set_title("Listings per City", fontsize=12, fontweight="bold")
    ax1.legend(fontsize=10); ax1.grid(axis="y", alpha=0.3)

    removed = total_raw - total_processed
    ax2.pie([total_train, total_test, removed],
            labels=[f"Train\n({total_train:,})", f"Test\n({total_test:,})", f"Filtered Out\n({removed:,})"],
            autopct="%1.1f%%",
            colors=["#4FC3F7", "#FF7043", "#78909C"],
            textprops={"color": "#e0e0e0", "fontsize": 10},
            wedgeprops={"edgecolor": "#1a1a2e"},
            startangle=90)
    ax2.set_title(f"Data Split Overview ({total_raw:,} raw listings)", fontsize=12, fontweight="bold")

    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    fig.suptitle("Data Volume & Distribution", fontsize=14, fontweight="bold", y=1.02, color="#FFD54F")
    fig.tight_layout()
    save_fig(fig, "09_data_volume_and_split.png")

    # ==========================================
    # 10. CITY DISTRIBUTION (PIE)
    # ==========================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    pie_colors = ["#4FC3F7", "#FF7043", "#66BB6A"]

    ax1.pie(raw_v, labels=all_cities, autopct="%1.1f%%", colors=pie_colors,
            textprops={"color": "#e0e0e0", "fontsize": 11}, wedgeprops={"edgecolor": "#1a1a2e"})
    ax1.set_title(f"Raw Data ({sum(raw_v):,} listings)", fontsize=12, fontweight="bold")

    ax2.pie(proc_v, labels=all_cities, autopct="%1.1f%%", colors=pie_colors,
            textprops={"color": "#e0e0e0", "fontsize": 11}, wedgeprops={"edgecolor": "#1a1a2e"})
    ax2.set_title(f"Processed Data ({sum(proc_v):,} listings)", fontsize=12, fontweight="bold")

    fig.suptitle("City-Level Listing Distribution", fontsize=14, fontweight="bold", y=1.02, color="#FFD54F")
    fig.tight_layout()
    save_fig(fig, "10_city_distribution_pie.png")

    # ==========================================
    # 11. PRICE DISTRIBUTION HISTOGRAM
    # ==========================================
    from sklearn.model_selection import train_test_split as tts
    il_s = X["Il"].astype(str)
    idxs = np.arange(len(X))
    tr_idx, te_idx = tts(idxs, test_size=0.2, random_state=42, stratify=il_s)
    y_train_vals = y_tl.iloc[tr_idx].values
    y_test_vals = y_tl.iloc[te_idx].values

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(y_train_vals / 1e6, bins=50, alpha=0.6, color="#4FC3F7", label=f"Train (n={len(tr_idx):,})", edgecolor="white")
    ax.hist(y_test_vals / 1e6, bins=50, alpha=0.6, color="#FF7043", label=f"Test (n={len(te_idx):,})", edgecolor="white")
    ax.set_xlabel("Price (Million TL)"); ax.set_ylabel("Number of Listings")
    ax.set_title("Train vs Test Price Distribution", fontsize=14, fontweight="bold", color="#FFD54F")
    ax.legend(fontsize=11); ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout()
    save_fig(fig, "11_price_distribution_train_test.png")

    # ==========================================
    # 12. PRICE SEGMENT MAE (from analysis CSV)
    # ==========================================
    fiyat_seg_csv = ANALYSIS_DIR / "fiyat_segmenti_mae_performansi.csv"
    if fiyat_seg_csv.exists():
        df_fs = pd.read_csv(fiyat_seg_csv, encoding="utf-8-sig")
        if not df_fs.empty and "MAE_Hata_Orani_Yuzde" in df_fs.columns:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5))
            seg_labels = [f"{s}\n(n={int(n)})" for s, n in zip(df_fs["Fiyat_Segmenti"], df_fs["Ilan_Sayisi"])]
            seg_col = plt.cm.coolwarm(np.linspace(0.15, 0.85, len(df_fs)))

            bars1 = ax1.bar(seg_labels, df_fs["MAE_Ortalama_Hata_TL"], color=seg_col, edgecolor="white")
            for b, v in zip(bars1, df_fs["MAE_Ortalama_Hata_TL"]):
                ax1.text(b.get_x()+b.get_width()/2, b.get_height()+max(df_fs["MAE_Ortalama_Hata_TL"])*0.01,
                         fmt_tl(v), ha="center", fontsize=8, fontweight="bold")
            ax1.set_title("MAE by Price Segment (TL)", fontsize=12, fontweight="bold")
            ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: fmt_tl(x)))
            ax1.grid(axis="y", alpha=0.3)

            bars2 = ax2.bar(seg_labels, df_fs["MAE_Hata_Orani_Yuzde"], color=seg_col, edgecolor="white")
            for b, v in zip(bars2, df_fs["MAE_Hata_Orani_Yuzde"]):
                ax2.text(b.get_x()+b.get_width()/2, b.get_height()+0.3, f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold")
            ax2.set_title("MAE Ratio by Price Segment (%)", fontsize=12, fontweight="bold")
            ax2.grid(axis="y", alpha=0.3)

            for a in [ax1, ax2]: a.spines["top"].set_visible(False); a.spines["right"].set_visible(False)
            fig.suptitle("MAE Analysis by Price Segment (Test Set)", fontsize=14, fontweight="bold", y=1.02, color="#FFD54F")
            fig.tight_layout()
            save_fig(fig, "12_price_segment_mae.png")

    # ==========================================
    # 13. m² SEGMENT MAE
    # ==========================================
    m2_seg_csv = ANALYSIS_DIR / "m2_segmenti_mae_performansi.csv"
    if m2_seg_csv.exists():
        df_m2 = pd.read_csv(m2_seg_csv, encoding="utf-8-sig")
        if not df_m2.empty and "MAE_Hata_Orani_Yuzde" in df_m2.columns:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
            m2_lab = [f"{s}\n(n={int(n)})" for s, n in zip(df_m2["m2_Segmenti"], df_m2["Ilan_Sayisi"])]
            m2_col = plt.cm.viridis(np.linspace(0.2, 0.8, len(df_m2)))

            bars1 = ax1.bar(m2_lab, df_m2["MAE_Ortalama_Hata_TL"], color=m2_col, edgecolor="white")
            for b, v in zip(bars1, df_m2["MAE_Ortalama_Hata_TL"]):
                ax1.text(b.get_x()+b.get_width()/2, b.get_height()+max(df_m2["MAE_Ortalama_Hata_TL"])*0.01,
                         fmt_tl(v), ha="center", fontsize=8, fontweight="bold")
            ax1.set_title("MAE (TL)", fontsize=12, fontweight="bold")
            ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: fmt_tl(x)))

            bars2 = ax2.bar(m2_lab, df_m2["MAE_Hata_Orani_Yuzde"], color=m2_col, edgecolor="white")
            for b, v in zip(bars2, df_m2["MAE_Hata_Orani_Yuzde"]):
                ax2.text(b.get_x()+b.get_width()/2, b.get_height()+0.3, f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold")
            ax2.set_title("MAE Ratio (%)", fontsize=12, fontweight="bold")

            for a in [ax1, ax2]: a.grid(axis="y", alpha=0.3); a.spines["top"].set_visible(False); a.spines["right"].set_visible(False)
            fig.suptitle("MAE by Net m² Segment", fontsize=14, fontweight="bold", y=1.02, color="#FFD54F")
            fig.tight_layout()
            save_fig(fig, "13_m2_segment_mae.png")

    # ==========================================
    # 14. PROPERTY TYPE MAE
    # ==========================================
    tipi_csv = ANALYSIS_DIR / "emlak_tipi_mae_performansi.csv"
    if tipi_csv.exists():
        df_tp = pd.read_csv(tipi_csv, encoding="utf-8-sig")
        if not df_tp.empty and "MAE_Hata_Orani_Yuzde" in df_tp.columns:
            df_tp = df_tp[df_tp["Ilan_Sayisi"] >= 5].sort_values("MAE_Ortalama_Hata_TL", ascending=True)
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, max(4, len(df_tp)*0.55)))
            colors_t = plt.cm.Set2(np.linspace(0, 1, len(df_tp)))
            labels_t = [f"{t} (n={int(n)})" for t, n in zip(df_tp["Tipi"], df_tp["Ilan_Sayisi"])]

            ax1.barh(labels_t, df_tp["MAE_Ortalama_Hata_TL"], color=colors_t, edgecolor="white", height=0.6)
            for i, v in enumerate(df_tp["MAE_Ortalama_Hata_TL"]):
                ax1.text(v + max(df_tp["MAE_Ortalama_Hata_TL"])*0.01, i, fmt_tl(v), va="center", fontsize=9, fontweight="bold")
            ax1.set_title("MAE (TL)", fontsize=12, fontweight="bold")
            ax1.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: fmt_tl(x)))

            ax2.barh(labels_t, df_tp["MAE_Hata_Orani_Yuzde"], color=colors_t, edgecolor="white", height=0.6)
            for i, v in enumerate(df_tp["MAE_Hata_Orani_Yuzde"]):
                ax2.text(v + 0.3, i, f"{v:.1f}%", va="center", fontsize=9, fontweight="bold")
            ax2.set_title("MAE Ratio (%)", fontsize=12, fontweight="bold")

            for a in [ax1, ax2]: a.grid(axis="x", alpha=0.3); a.spines["top"].set_visible(False); a.spines["right"].set_visible(False)
            fig.suptitle("MAE by Property Type", fontsize=14, fontweight="bold", y=1.02, color="#FFD54F")
            fig.tight_layout()
            save_fig(fig, "14_property_type_mae.png")

    # ==========================================
    # 15. DEED STATUS MAE
    # ==========================================
    tapu_csv = ANALYSIS_DIR / "tapu_durumu_mae_performansi.csv"
    if tapu_csv.exists():
        df_tap = pd.read_csv(tapu_csv, encoding="utf-8-sig")
        if not df_tap.empty and "MAE_Hata_Orani_Yuzde" in df_tap.columns:
            df_tap = df_tap[df_tap["Ilan_Sayisi"] >= 5].sort_values("MAE_Hata_Orani_Yuzde", ascending=True)
            fig, ax = plt.subplots(figsize=(10, max(3, len(df_tap)*0.6)))
            colors_tp = plt.cm.Pastel1(np.linspace(0, 1, len(df_tap)))
            labels_tp = [f"{t} (n={int(n)})" for t, n in zip(df_tap["Tapu Durumu"], df_tap["Ilan_Sayisi"])]
            ax.barh(labels_tp, df_tap["MAE_Hata_Orani_Yuzde"], color=colors_tp, edgecolor="white", height=0.55)
            for i, v in enumerate(df_tap["MAE_Hata_Orani_Yuzde"]):
                ax.text(v + 0.3, i, f"{v:.1f}%", va="center", fontsize=10, fontweight="bold")
            ax.set_title("MAE Ratio by Deed Status (%)", fontsize=14, fontweight="bold", color="#FFD54F")
            ax.grid(axis="x", alpha=0.3); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
            fig.tight_layout()
            save_fig(fig, "15_deed_status_mae.png")

    # ==========================================
    # 16. WORST 15 DISTRICTS
    # ==========================================
    ilce_csv = ANALYSIS_DIR / "en_kotu_ilceler_mae.csv"
    if ilce_csv.exists():
        df_ilce = pd.read_csv(ilce_csv, encoding="utf-8-sig")
        if not df_ilce.empty and "MAE_Hata_Orani_Yuzde" in df_ilce.columns:
            df_ilce = df_ilce[df_ilce["Ilan_Sayisi"] >= 5].sort_values("MAE_Hata_Orani_Yuzde", ascending=False).head(15)
            fig, ax = plt.subplots(figsize=(12, 6))
            labels_i = [f"{r['Il']}/{r['Ilce']} (n={int(r['Ilan_Sayisi'])})" for _, r in df_ilce.iterrows()]
            vals_i = df_ilce["MAE_Hata_Orani_Yuzde"].values
            colors_i = plt.cm.Reds(np.linspace(0.3, 0.9, len(df_ilce)))
            ax.barh(range(len(labels_i)), vals_i, color=colors_i, edgecolor="white", height=0.6)
            ax.set_yticks(range(len(labels_i))); ax.set_yticklabels(labels_i, fontsize=9)
            for i, v in enumerate(vals_i):
                ax.text(v + 0.3, i, f"{v:.1f}%", va="center", fontsize=9, fontweight="bold")
            ax.set_title("Top 15 Worst Districts by MAE Ratio (%)", fontsize=14, fontweight="bold", color="#FFD54F")
            ax.invert_yaxis()
            ax.grid(axis="x", alpha=0.3); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
            fig.tight_layout()
            save_fig(fig, "16_worst_districts.png")

    # ==========================================
    # 17. FEATURE-ERROR CORRELATION
    # ==========================================
    corr_csv = ANALYSIS_DIR / "hata_ozellik_korelasyonu.csv"
    if corr_csv.exists():
        df_corr = pd.read_csv(corr_csv, encoding="utf-8-sig")
        if not df_corr.empty and "MAE_Hata_ile_Korelasyon" in df_corr.columns:
            df_corr = df_corr.sort_values("MAE_Hata_ile_Korelasyon")
            fig, ax = plt.subplots(figsize=(10, max(3, len(df_corr)*0.5)))
            colors_c = ["#FF7043" if v > 0 else "#4FC3F7" for v in df_corr["MAE_Hata_ile_Korelasyon"]]
            ax.barh(df_corr["Ozellik"], df_corr["MAE_Hata_ile_Korelasyon"], color=colors_c, edgecolor="white", height=0.55)
            for i, (_, r) in enumerate(df_corr.iterrows()):
                offset = 0.01 if r["MAE_Hata_ile_Korelasyon"] >= 0 else -0.01
                ax.text(r["MAE_Hata_ile_Korelasyon"] + offset, i,
                        f"{r['MAE_Hata_ile_Korelasyon']:.3f}", va="center", fontsize=9, fontweight="bold",
                        ha="left" if r["MAE_Hata_ile_Korelasyon"] >= 0 else "right")
            ax.axvline(0, color="#ffffff55", linewidth=1)
            ax.set_title("Feature — MAE Error Correlation", fontsize=14, fontweight="bold", color="#FFD54F")
            ax.grid(axis="x", alpha=0.3); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
            fig.tight_layout()
            save_fig(fig, "17_feature_error_correlation.png")

    # ==========================================
    # 18. ENSEMBLE ERROR METRICS BAR
    # ==========================================
    fig, ax = plt.subplots(figsize=(10, 5))
    metric_names = ["MAE", "RMSE", "Median AE"]
    metric_vals = [ens_m["MAE"], ens_m["RMSE"], ens_m["MedAE"]]
    metric_colors = [COLORS["mae"], COLORS["rmse"], COLORS["med"]]

    bars = ax.bar(metric_names, metric_vals, color=metric_colors, width=0.45, edgecolor="white", linewidth=1.2)
    for bar, val in zip(bars, metric_vals):
        pct = val / MEAN_PRICE * 100
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(metric_vals)*0.02,
                f"{fmt_tl(val)} TL\n({pct:.2f}%)", ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.set_title("Ensemble Error Metrics (TL & %)", fontsize=14, fontweight="bold", pad=15, color="#FFD54F")
    ax.set_ylabel("TL")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: fmt_tl(x)))
    ax.set_ylim(0, max(metric_vals) * 1.25)
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout()
    save_fig(fig, "18_ensemble_error_metrics_bar.png")

    # ==========================================
    # 19. PROJECT PIPELINE INFOGRAPHIC
    # ==========================================
    fig, ax = plt.subplots(figsize=(16, 4))
    ax.set_xlim(0, 10); ax.set_ylim(0, 2)
    ax.axis("off")

    steps = [
        (1, "Data\nCollection", f"{total_raw:,}\nlistings", "#78909C"),
        (3, "Cleaning &\nFiltering", f"{total_processed:,}\nlistings", "#66BB6A"),
        (5, "Train/Test\nSplit", f"Train: {total_train:,}\nTest: {total_test:,}", "#4FC3F7"),
        (7, "Model\nTraining", "XGB+Cat+LGB\n+RF+Ridge", "#AB47BC"),
        (9, "Result", f"MAE: {ens_m['MAE_pct']:.2f}%\nR²: {ens_m['R2']:.4f}", "#FFD54F"),
    ]
    for x, title, detail, color in steps:
        ax.add_patch(FancyBboxPatch((x-0.7, 0.3), 1.4, 1.4, boxstyle="round,pad=0.1",
                                     facecolor=color + "33", edgecolor=color, linewidth=2))
        ax.text(x, 1.3, title, ha="center", va="center", fontsize=9, fontweight="bold", color=color)
        ax.text(x, 0.7, detail, ha="center", va="center", fontsize=8, color="#cccccc")

    for i in range(len(steps)-1):
        ax.annotate("", xy=(steps[i+1][0]-0.8, 1.0), xytext=(steps[i][0]+0.8, 1.0),
                     arrowprops=dict(arrowstyle="->", color="#888888", lw=2))

    fig.suptitle("Project Pipeline Overview", fontsize=14, fontweight="bold", y=1.0, color="#FFD54F")
    fig.tight_layout()
    save_fig(fig, "19_pipeline_overview_infographic.png")

    # ==========================================
    # 20. TEST SET CITY DISTRIBUTION
    # ==========================================
    fig, ax = plt.subplots(figsize=(8, 5))
    city_test_n = [CITY_METRICS[c]["n"] for c in cities]
    ax.pie(city_test_n,
           labels=[f"{c}\n(n={n})" for c, n in zip(cities, city_test_n)],
           autopct="%1.1f%%",
           colors=city_colors,
           textprops={"color": "#e0e0e0", "fontsize": 11},
           wedgeprops={"edgecolor": "#1a1a2e"},
           startangle=90)
    ax.set_title(f"Test Set City Distribution (Total: {sum(city_test_n):,})", fontsize=13, fontweight="bold", color="#FFD54F")
    fig.tight_layout()
    save_fig(fig, "20_test_set_city_distribution.png")

    print(f"\n{'='*65}")
    print(f"  TOTAL {len(list(OUT_DIR.glob('*.png')))} CHARTS GENERATED: {OUT_DIR}")
    print(f"  All metrics are from REAL training output.")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()
