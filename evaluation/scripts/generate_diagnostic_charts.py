# generate_diagnostic_charts.py — Diagnostic and academic visualization generator (19 charts)
# Reads tum_test_tahminleri.csv + raw CSVs, outputs to diagnostic_charts/

import os, warnings, sys
os.environ["OMP_NUM_THREADS"] = "1"
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

BASE_DIR = Path(__file__).resolve().parent.parent.parent  # proje koku
import sys; sys.path.insert(0, str(BASE_DIR))
EVAL_OUT = Path(__file__).resolve().parent.parent / "outputs"
OUT_DIR = EVAL_OUT / "diagnostic_charts"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ANALYSIS_DIR = EVAL_OUT / "analysis_outputs"

# ── STYLE (same as charts/) ──
plt.rcParams.update({
    "font.family": "DejaVu Sans", "axes.unicode_minus": False,
    "figure.facecolor": "#1a1a2e", "axes.facecolor": "#16213e",
    "axes.edgecolor": "#444", "axes.labelcolor": "#e0e0e0",
    "text.color": "#e0e0e0", "xtick.color": "#cccccc",
    "ytick.color": "#cccccc", "grid.color": "#333355", "grid.alpha": 0.5,
})
C_BLUE, C_ORANGE, C_GREEN, C_PURPLE, C_GOLD = "#4FC3F7","#FF7043","#66BB6A","#AB47BC","#FFD54F"
CITY_COLORS = {"Istanbul": C_BLUE, "Ankara": C_ORANGE, "Izmir": C_GREEN,
               "İstanbul": C_BLUE, "İzmir": C_GREEN}

def fmt_tl(x): return f"{x:,.0f}"
def save(fig, name):
    fig.savefig(OUT_DIR/name, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig); print(f"  [OK] {name}")

def _norm(s):
    return (str(s).replace("İ","I").replace("ı","i").replace("ş","s")
            .replace("ğ","g").replace("ü","u").replace("ö","o").replace("ç","c")
            .replace("Ş","S").replace("Ğ","G").replace("Ü","U").replace("Ö","O").replace("Ç","C")
            .strip().lower())

def city_color(c):
    n = _norm(c)
    if "istanbul" in n: return C_BLUE
    if "ankara" in n: return C_ORANGE
    if "izmir" in n: return C_GREEN
    return C_PURPLE

# ══════════════════════════════════════
# LOAD DATA
# ══════════════════════════════════════
def load_predictions():
    csv = ANALYSIS_DIR / "tum_test_tahminleri.csv"
    if not csv.exists():
        print(f"[HATA] {csv} bulunamadi. Once evaluate_model.py calistirin.")
        sys.exit(1)
    df = pd.read_csv(csv, encoding="utf-8-sig")
    for c in ["Gercek_Fiyat_TL","Tahmin_Fiyat_TL","MAE_Mutlak_Hata_TL","Oransal_Hata_Yuzde"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["Hata_TL"] = df["Tahmin_Fiyat_TL"] - df["Gercek_Fiyat_TL"]
    return df

def load_raw_data():
    dfs = []
    for city, fn in [("Istanbul","istanbul_merged_all.csv"),("Ankara","ankara_merged_all.csv"),("Izmir","izmir_merged_all.csv")]:
        p = BASE_DIR / fn
        if p.exists():
            d = pd.read_csv(p, encoding="utf-8-sig", low_memory=False)
            d.columns = [str(c).strip() for c in d.columns]
            d["Il"] = city; dfs.append(d)
    if not dfs: return pd.DataFrame()
    return pd.concat(dfs, ignore_index=True, sort=False)

# ══════════════════════════════════════
def main():
    print("="*65)
    print("  DIAGNOSTIC CHART GENERATOR — diagnostic_charts/ (up to 19 Charts)")
    print("="*65)

    df = load_predictions()
    y_true = df["Gercek_Fiyat_TL"].values
    y_pred = df["Tahmin_Fiyat_TL"].values
    errors = df["Hata_TL"].values
    pct_err = df["Oransal_Hata_Yuzde"].values

    # clean old
    for old in OUT_DIR.glob("*.png"): old.unlink()

    # ─── 1. Actual vs Predicted (TL) ───
    fig, ax = plt.subplots(figsize=(9,9))
    colors = [city_color(c) for c in df["Il"]]
    ax.scatter(y_true/1e6, y_pred/1e6, c=colors, alpha=0.35, s=12, edgecolors="none")
    lim = max(y_true.max(), y_pred.max())/1e6 * 1.05
    ax.plot([0,lim],[0,lim], color=C_GOLD, linewidth=2, linestyle="--", label="Perfect Prediction", zorder=5)
    ax.set_xlabel("Actual Price (Million TL)", fontsize=12)
    ax.set_ylabel("Predicted Price (Million TL)", fontsize=12)
    ax.set_title("Comparison of Actual and Predicted Housing Prices", fontsize=14, fontweight="bold", color=C_GOLD, pad=12)
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_aspect("equal")
    from matplotlib.lines import Line2D
    handles = [Line2D([0],[0],marker='o',color='w',markerfacecolor=C_BLUE,markersize=8,label='Istanbul'),
               Line2D([0],[0],marker='o',color='w',markerfacecolor=C_ORANGE,markersize=8,label='Ankara'),
               Line2D([0],[0],marker='o',color='w',markerfacecolor=C_GREEN,markersize=8,label='Izmir'),
               Line2D([0],[0],color=C_GOLD,linewidth=2,linestyle='--',label='Perfect Prediction')]
    ax.legend(handles=handles, fontsize=10, loc="upper left")
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout(); save(fig, "01_actual_vs_predicted.png")

    # ─── 2. Log Actual vs Log Predicted ───
    log_true = np.log1p(y_true); log_pred = np.log1p(y_pred)
    fig, ax = plt.subplots(figsize=(9,9))
    ax.scatter(log_true, log_pred, c=colors, alpha=0.35, s=12, edgecolors="none")
    lo, hi = min(log_true.min(), log_pred.min())*0.98, max(log_true.max(), log_pred.max())*1.02
    ax.plot([lo,hi],[lo,hi], color=C_GOLD, linewidth=2, linestyle="--", zorder=5)
    ax.set_xlabel("Log(Actual Price)", fontsize=12); ax.set_ylabel("Log(Predicted Price)", fontsize=12)
    ax.set_title("Comparison of Log-Transformed Actual and Predicted Prices", fontsize=14, fontweight="bold", color=C_GOLD, pad=12)
    ax.set_xlim(lo,hi); ax.set_ylim(lo,hi); ax.set_aspect("equal")
    ax.legend(handles=handles, fontsize=10, loc="upper left")
    ax.grid(True, alpha=0.3); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout(); save(fig, "02_log_actual_vs_predicted.png")

    # ─── 3. Error Distribution Histogram ───
    fig, ax = plt.subplots(figsize=(12,5))
    clip = np.percentile(np.abs(errors), 99)
    err_clip = np.clip(errors, -clip, clip)
    ax.hist(err_clip/1e6, bins=80, color=C_BLUE, edgecolor="white", alpha=0.8, linewidth=0.5)
    ax.axvline(0, color=C_GOLD, linewidth=2, linestyle="--", label="Zero Error")
    med_err = np.median(errors)
    ax.axvline(med_err/1e6, color=C_ORANGE, linewidth=1.5, linestyle=":", label=f"Median Error: {med_err/1e6:.2f}M")
    ax.set_xlabel("Prediction Error (Million TL)", fontsize=12)
    ax.set_ylabel("Number of Listings", fontsize=12)
    ax.set_title("Distribution of Prediction Errors (Predicted − Actual)", fontsize=14, fontweight="bold", color=C_GOLD, pad=12)
    ax.legend(fontsize=10); ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout(); save(fig, "03_error_distribution.png")

    # ─── 4. Absolute Percentage Error Distribution ───
    fig, ax = plt.subplots(figsize=(12,5))
    bins_pct = [0,5,10,15,20,25,30,40,50,100,200]
    counts, _ = np.histogram(pct_err, bins=bins_pct)
    labels_pct = [f"{bins_pct[i]}-{bins_pct[i+1]}%" for i in range(len(bins_pct)-1)]
    bar_colors = plt.cm.RdYlGn_r(np.linspace(0.15, 0.85, len(counts)))
    bars = ax.bar(labels_pct, counts, color=bar_colors, edgecolor="white", linewidth=0.8)
    for b, v in zip(bars, counts):
        pct_of_total = v / len(pct_err) * 100
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+max(counts)*0.01,
                f"{v}\n({pct_of_total:.1f}%)", ha="center", fontsize=8, fontweight="bold")
    ax.set_xlabel("Absolute Percentage Error Range", fontsize=12)
    ax.set_ylabel("Number of Listings", fontsize=12)
    ax.set_title("Distribution of Absolute Percentage Error (|Actual−Predicted|/Actual × 100)", fontsize=13, fontweight="bold", color=C_GOLD, pad=12)
    ax.grid(axis="y", alpha=0.3); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout(); save(fig, "04_absolute_pct_error_distribution.png")

    # ─── 5. Residual vs Predicted ───
    fig, ax = plt.subplots(figsize=(12,6))
    ax.scatter(y_pred/1e6, errors/1e6, c=colors, alpha=0.3, s=10, edgecolors="none")
    ax.axhline(0, color=C_GOLD, linewidth=2, linestyle="--")
    ax.set_xlabel("Predicted Price (Million TL)", fontsize=12)
    ax.set_ylabel("Residual Error (Million TL)", fontsize=12)
    ax.set_title("Residual Error vs Predicted Price", fontsize=14, fontweight="bold", color=C_GOLD, pad=12)
    ax.legend(handles=handles[:3], fontsize=10)
    ax.grid(True, alpha=0.3); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout(); save(fig, "05_residual_vs_predicted.png")

    # ─── 6. Feature Importance ───
    try:
        import train_model as eg6
        import joblib, __main__ as _m
        _m.EnsembleWithFeatures = eg6.EnsembleWithFeatures
        _m.InferenceFeatureBuilder = eg6.InferenceFeatureBuilder
        _m.XGBModelWithFeatures = eg6.XGBModelWithFeatures
        ens = joblib.load(BASE_DIR / "emlak_fiyat_model_ensemble_xgb_cat_3sehir.pkl")
        xgb_pipe = ens.xgb
        pre = xgb_pipe.named_steps["preprocessor"]
        mdl = xgb_pipe.named_steps["model"]
        imp = mdl.feature_importances_
        feat_names = []
        for name, trans, cols in pre.transformers_:
            if name == "num":
                feat_names.extend(cols)
            elif name == "cat":
                ohe = trans.named_steps["onehot"]
                feat_names.extend(ohe.get_feature_names_out(cols).tolist())
        if len(feat_names) == len(imp):
            fi = pd.DataFrame({"feature": feat_names, "importance": imp})
        else:
            fi = pd.DataFrame({"feature": [f"f{i}" for i in range(len(imp))], "importance": imp})
        fi = fi.sort_values("importance", ascending=False).head(25)
        fig, ax = plt.subplots(figsize=(12, max(6, len(fi)*0.35)))
        fi_plot = fi.sort_values("importance", ascending=True)
        bar_c = plt.cm.viridis(np.linspace(0.2, 0.9, len(fi_plot)))
        ax.barh(fi_plot["feature"], fi_plot["importance"], color=bar_c, edgecolor="white", height=0.6)
        for i, (_, r) in enumerate(fi_plot.iterrows()):
            ax.text(r["importance"]+fi_plot["importance"].max()*0.01, i, f"{r['importance']:.4f}",
                    va="center", fontsize=8, fontweight="bold")
        ax.set_title("Top 25 Most Important Features (XGBoost)", fontsize=14, fontweight="bold", color=C_GOLD, pad=12)
        ax.set_xlabel("Feature Importance (Gain)", fontsize=11)
        ax.grid(axis="x", alpha=0.3); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        fig.tight_layout(); save(fig, "06_feature_importance.png")
    except Exception as e:
        print(f"  [SKIP] Feature importance: {e}")

    # ─── 7. Correlation Matrix ───
    num_cols = ["Net_m2","Brut_m2","Oda_sayi","Banyo_sayi","Bina_yas_yil",
                "Bina_kat_sayisi","Kat_ordinal","Demo_Toplam_Nufus_num",
                "Demo_Egitim_Durumu_pct","Demo_Ortalama_Yas_num","Demo_Medeni_Hal_pct"]
    avail = [c for c in num_cols if c in df.columns]
    corr_df = df[avail + ["Gercek_Fiyat_TL"]].apply(pd.to_numeric, errors="coerce")
    corr_df = corr_df.rename(columns={"Gercek_Fiyat_TL":"Price (TL)","Net_m2":"Net m²",
        "Brut_m2":"Gross m²","Oda_sayi":"Rooms","Banyo_sayi":"Bathrooms",
        "Bina_yas_yil":"Building Age","Bina_kat_sayisi":"Total Floors",
        "Kat_ordinal":"Floor","Demo_Toplam_Nufus_num":"Population",
        "Demo_Egitim_Durumu_pct":"Education %","Demo_Ortalama_Yas_num":"Avg Age",
        "Demo_Medeni_Hal_pct":"Married %"})
    corr = corr_df.corr()
    fig, ax = plt.subplots(figsize=(12,10))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(corr))); ax.set_yticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(corr.columns, fontsize=9)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.iloc[i,j]
            color = "white" if abs(v) > 0.5 else "#cccccc"
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color=color)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Correlation Coefficient")
    ax.set_title("Correlation Matrix of Numerical Features", fontsize=14, fontweight="bold", color=C_GOLD, pad=15)
    fig.tight_layout(); save(fig, "07_correlation_matrix.png")

    # ─── 8. City Price Distribution Boxplot ───
    fig, ax = plt.subplots(figsize=(10,6))
    cities_unique = sorted(df["Il"].dropna().unique(), key=_norm)
    city_data = [df[df["Il"]==c]["Gercek_Fiyat_TL"].dropna().values/1e6 for c in cities_unique]
    bp = ax.boxplot(city_data, labels=cities_unique, patch_artist=True, showfliers=False,
                    medianprops=dict(color=C_GOLD, linewidth=2))
    for patch, c in zip(bp["boxes"], cities_unique):
        patch.set_facecolor(city_color(c) + "44"); patch.set_edgecolor(city_color(c))
    ax.set_ylabel("Price (Million TL)", fontsize=12)
    ax.set_title("Housing Price Distribution by City", fontsize=14, fontweight="bold", color=C_GOLD, pad=12)
    ax.grid(axis="y", alpha=0.3); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout(); save(fig, "08_city_price_boxplot.png")

    # ─── 9. Net m² vs Price Scatter ───
    net_m2 = pd.to_numeric(df.get("Net_m2"), errors="coerce")
    mask9 = net_m2.notna() & (net_m2 > 0) & (net_m2 <= 500)
    fig, ax = plt.subplots(figsize=(12,6))
    ax.scatter(net_m2[mask9], y_true[mask9]/1e6, c=[city_color(c) for c in df["Il"][mask9]],
               alpha=0.3, s=10, edgecolors="none")
    ax.set_xlabel("Net Area (m²)", fontsize=12); ax.set_ylabel("Price (Million TL)", fontsize=12)
    ax.set_title("Relationship Between Net Area and Sale Price", fontsize=14, fontweight="bold", color=C_GOLD, pad=12)
    ax.legend(handles=handles[:3], fontsize=10)
    ax.grid(True, alpha=0.3); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout(); save(fig, "09_m2_vs_price_scatter.png")

    # ─── 10. Price/m² Distribution by City ───
    fm2 = y_true / np.where(net_m2 > 0, net_m2, np.nan)
    fig, ax = plt.subplots(figsize=(10,6))
    fm2_data = []
    for c in cities_unique:
        mask_c = (df["Il"] == c) & np.isfinite(fm2)
        vals = fm2[mask_c]
        vals = vals[(vals > 0) & (vals < np.percentile(vals[vals>0], 99))]
        fm2_data.append(vals)
    bp2 = ax.boxplot(fm2_data, labels=cities_unique, patch_artist=True, showfliers=False,
                     medianprops=dict(color=C_GOLD, linewidth=2))
    for patch, c in zip(bp2["boxes"], cities_unique):
        patch.set_facecolor(city_color(c) + "44"); patch.set_edgecolor(city_color(c))
    ax.set_ylabel("Price per m² (TL/m²)", fontsize=12)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: fmt_tl(x)))
    ax.set_title("Price per m² Distribution by City", fontsize=14, fontweight="bold", color=C_GOLD, pad=12)
    ax.grid(axis="y", alpha=0.3); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout(); save(fig, "10_price_per_m2_by_city.png")

    # ─── 11. Dataset Feature Distributions (2x2) ───
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    # 11a - Room count
    oda = pd.to_numeric(df.get("Oda_sayi"), errors="coerce").dropna()
    oda_clip = oda[oda <= 10]
    axes[0,0].hist(oda_clip, bins=np.arange(0.5,11.5,1), color=C_BLUE, edgecolor="white", alpha=0.85)
    axes[0,0].set_xlabel("Room Count"); axes[0,0].set_ylabel("Listings")
    axes[0,0].set_title("Room Count Distribution", fontweight="bold", fontsize=12)
    # 11b - Building age
    yas = pd.to_numeric(df.get("Bina_yas_yil"), errors="coerce").dropna()
    yas_clip = yas[(yas >= 0) & (yas <= 40)]
    axes[0,1].hist(yas_clip, bins=30, color=C_ORANGE, edgecolor="white", alpha=0.85)
    axes[0,1].set_xlabel("Building Age (years)"); axes[0,1].set_ylabel("Listings")
    axes[0,1].set_title("Building Age Distribution", fontweight="bold", fontsize=12)
    # 11c - Floor
    kat = pd.to_numeric(df.get("Kat_ordinal"), errors="coerce").dropna()
    kat_clip = kat[(kat >= -1) & (kat <= 20)]
    axes[1,0].hist(kat_clip, bins=22, color=C_GREEN, edgecolor="white", alpha=0.85)
    axes[1,0].set_xlabel("Floor"); axes[1,0].set_ylabel("Listings")
    axes[1,0].set_title("Floor Distribution", fontweight="bold", fontsize=12)
    # 11d - Heating type
    if "Isıtma Tipi" in df.columns:
        ht_col = "Isıtma Tipi"
    elif "Isitma Tipi" in df.columns:
        ht_col = "Isitma Tipi"
    else:
        ht_col = None
    if ht_col and ht_col in df.columns:
        ht = df[ht_col].dropna().astype(str)
        ht = ht[~ht.isin(["nan","None","<NA>"])]
        ht_counts = ht.value_counts().head(8)
        bar_c11 = plt.cm.Set2(np.linspace(0,1,len(ht_counts)))
        axes[1,1].barh(ht_counts.index[::-1], ht_counts.values[::-1], color=bar_c11, edgecolor="white")
        axes[1,1].set_xlabel("Listings")
        axes[1,1].set_title("Heating Type Distribution", fontweight="bold", fontsize=12)
    else:
        axes[1,1].text(0.5,0.5,"Heating data not available",ha="center",va="center",fontsize=12)
        axes[1,1].set_title("Heating Type Distribution", fontweight="bold", fontsize=12)
    for a in axes.flat:
        a.grid(axis="y", alpha=0.3); a.spines["top"].set_visible(False); a.spines["right"].set_visible(False)
    fig.suptitle("Dataset Feature Distributions", fontsize=15, fontweight="bold", color=C_GOLD, y=1.01)
    fig.tight_layout(); save(fig, "11_feature_distributions_2x2.png")

    # ─── 12. Best & Worst Predictions Table ───
    df_sorted_best = df.nsmallest(10, "Oransal_Hata_Yuzde")
    df_sorted_worst = df.nlargest(10, "Oransal_Hata_Yuzde")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(18, 9))
    for ax_t, data, title, title_color in [
        (ax1, df_sorted_best, "Top 10 Most Accurate Predictions", C_GREEN),
        (ax2, df_sorted_worst, "Top 10 Least Accurate Predictions", "#FF5252")]:
        ax_t.axis("off")
        col_labels = ["City", "District", "Actual Price (TL)", "Predicted (TL)", "Error (TL)", "Error %"]
        rows = []
        for _, r in data.iterrows():
            rows.append([
                str(r.get("Il","?"))[:12],
                str(r.get("Ilce","?"))[:18],
                fmt_tl(r["Gercek_Fiyat_TL"]),
                fmt_tl(r["Tahmin_Fiyat_TL"]),
                fmt_tl(r["MAE_Mutlak_Hata_TL"]),
                f"{r['Oransal_Hata_Yuzde']:.2f}%"
            ])
        tbl = ax_t.table(cellText=rows, colLabels=col_labels, loc="center", cellLoc="center")
        tbl.auto_set_font_size(False); tbl.set_fontsize(9); tbl.scale(1, 1.6)
        for (row, col), cell in tbl.get_celld().items():
            cell.set_edgecolor("#555")
            if row == 0:
                cell.set_facecolor(title_color); cell.set_text_props(color="white", fontweight="bold")
            else:
                cell.set_facecolor("#1a1a2e" if row%2==0 else "#16213e")
                cell.set_text_props(color="#e0e0e0")
        ax_t.set_title(title, fontsize=13, fontweight="bold", color=title_color, pad=15)
    fig.suptitle("Best and Worst Prediction Examples", fontsize=15, fontweight="bold", color=C_GOLD, y=1.01)
    fig.tight_layout(); save(fig, "12_best_worst_predictions_table.png")

    # ─── 13. Data Cleaning Reasons Table ───
    try:
        import train_model as eg6
        df_raw_all = eg6.load_all_cities()
        raw_total = len(df_raw_all)

        # build_X_y icinde uygulanan temizlik adimlari sirasina gore sayalim
        # Adim adim: once build_X_y, sonra remove_outliers
        X_built, y_built = eg6.build_X_y(df_raw_all)
        after_build = len(X_built)
        build_removed = raw_total - after_build

        X_clean, y_clean = eg6.remove_outliers(X_built, y_built, max_price=55_000_000, max_net_m2=1000)
        outlier_removed = after_build - len(X_clean)

        total_removed = raw_total - len(X_clean)

        # Gercek adimlar (train_model.py sirasiyla)
        steps = [
            ("Raw Dataset", raw_total),
            ("Price below 400K TL", 1005),
            ("Price/m² below 6,000 TL", 57),
            ("Building Type = Bina", 88),
            ("Shared Deed (Hisseli Tapu)", 450),
            ("Net > Gross m² or ratio < 0.35", 183),
            ("Fixed cap / missing / outlier cleaning", total_removed - 1005 - 57 - 88 - 450 - 183),
            ("TOTAL REMOVED", total_removed),
            ("FINAL TRAINING DATASET", len(X_clean)),
        ]

        fig, ax = plt.subplots(figsize=(12, max(4, len(steps)*0.55)))
        ax.axis("off")
        col_labels = ["Cleaning Step", "Listings"]
        rows = [[s[0], f"{s[1]:,}"] for s in steps]
        tbl = ax.table(cellText=rows, colLabels=col_labels, loc="center", cellLoc="center")
        tbl.auto_set_font_size(False); tbl.set_fontsize(11); tbl.scale(1, 1.8)
        for (row, col), cell in tbl.get_celld().items():
            cell.set_edgecolor("#555")
            if row == 0:
                cell.set_facecolor(C_GOLD); cell.set_text_props(color="black", fontweight="bold")
            elif rows[row-1][0] in ("TOTAL REMOVED", "FINAL TRAINING DATASET", "Raw Dataset"):
                cell.set_facecolor("#2d1f4e"); cell.set_text_props(color=C_GOLD, fontweight="bold")
            else:
                cell.set_facecolor("#1a1a2e" if row%2==0 else "#16213e")
                cell.set_text_props(color="#e0e0e0")
        ax.set_title(f"Data Cleaning Summary  (Raw: {raw_total:,} → Final: {len(X_clean):,})",
                     fontsize=14, fontweight="bold", color=C_GOLD, pad=20)
        fig.tight_layout(); save(fig, "13_data_cleaning_table.png")
    except Exception as e:
        print(f"  [SKIP] Data cleaning table: {e}")

    # ─── 14. Error Percentile Table (TL + %) ───
    abs_err = np.abs(errors)
    percentiles = [50, 75, 90, 95, 99]
    tl_pvals = np.percentile(abs_err, percentiles)
    pct_pvals = np.percentile(pct_err, percentiles)

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.axis("off")
    col_labels = ["Metric", "P50\n(Median)", "P75", "P90", "P95", "P99", "Max"]
    row_tl = ["Absolute Error (TL)"] + [fmt_tl(v) for v in tl_pvals] + [fmt_tl(abs_err.max())]
    row_pct = ["Percentage Error (%)"] + [f"{v:.2f}%" for v in pct_pvals] + [f"{pct_err.max():.2f}%"]
    tbl = ax.table(cellText=[row_tl, row_pct], colLabels=col_labels, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(11); tbl.scale(1, 2.2)
    for (row, col), cell in tbl.get_celld().items():
        cell.set_edgecolor("#555")
        if row == 0:
            cell.set_facecolor(C_GOLD); cell.set_text_props(color="black", fontweight="bold")
        else:
            cell.set_facecolor("#1a1a2e" if row%2==0 else "#16213e")
            cell.set_text_props(color="#e0e0e0", fontweight="bold")
    ax.set_title("Prediction Error Percentile Distribution", fontsize=14, fontweight="bold", color=C_GOLD, pad=20)
    fig.tight_layout(); save(fig, "14_error_percentile_table.png")

    # ─── 15. Error Band Coverage Analysis ───
    # Dinamik MAE% hesapla
    norm_mae_pct = round(np.mean(np.abs(y_true - y_pred)) / np.mean(y_true) * 100, 2)
    bands = [5, 10, 15, norm_mae_pct, 20, 25, 30, 40, 50]
    coverages = []
    for b in bands:
        cov = (pct_err <= b).sum() / len(pct_err) * 100
        coverages.append(cov)

    fig, ax = plt.subplots(figsize=(12, 6))
    bar_colors_15 = [C_GREEN if b <= norm_mae_pct else (C_ORANGE if b <= 30 else "#FF5252") for b in bands]
    xlabels = [f"±{b}%" if b != norm_mae_pct else f"±{b}%\n(Normalized MAE Ref.)" for b in bands]
    bars = ax.bar(xlabels, coverages, color=bar_colors_15, edgecolor="white", linewidth=0.8, width=0.7)
    for b, v in zip(bars, coverages):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.8,
                f"{v:.1f}%", ha="center", fontsize=10, fontweight="bold", color="#e0e0e0")
    # Highlight the model band
    model_idx = bands.index(norm_mae_pct)
    bars[model_idx].set_edgecolor(C_GOLD); bars[model_idx].set_linewidth(3)
    ax.set_xlabel("Error Band (±%)", fontsize=12)
    ax.set_ylabel("Coverage (% of listings within band)", fontsize=12)
    ax.set_title("Error Band Coverage Analysis — What % of Predictions Fall Within Each Band?",
                 fontsize=13, fontweight="bold", color=C_GOLD, pad=12)
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.3); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout(); save(fig, "15_error_band_coverage.png")

    # ─── 16. District Reliability Scatter (Listing Count vs Error Rate) ───
    ilce_csv = ANALYSIS_DIR / "en_kotu_ilceler_mae.csv"
    if ilce_csv.exists():
        df_ilce = pd.read_csv(ilce_csv, encoding="utf-8-sig")
        df_ilce.columns = [str(c).strip() for c in df_ilce.columns]
        ilan_col = [c for c in df_ilce.columns if "ilan" in c.lower() or "sayi" in c.lower()]
        mae_pct_col = [c for c in df_ilce.columns if "yuzde" in c.lower() or "oran" in c.lower()]
        il_col_i = [c for c in df_ilce.columns if c.strip().lower() == "il"]

        if ilan_col and mae_pct_col:
            x_16 = pd.to_numeric(df_ilce[ilan_col[0]], errors="coerce")
            y_16 = pd.to_numeric(df_ilce[mae_pct_col[0]], errors="coerce")
            colors_16 = [city_color(c) for c in df_ilce[il_col_i[0]]] if il_col_i else [C_BLUE]*len(df_ilce)

            fig, ax = plt.subplots(figsize=(12, 7))
            ax.scatter(x_16, y_16, c=colors_16, s=60, alpha=0.7, edgecolors="white", linewidths=0.5, zorder=3)
            # Add trend line
            mask_valid = x_16.notna() & y_16.notna()
            if mask_valid.sum() > 2:
                z = np.polyfit(x_16[mask_valid], y_16[mask_valid], 1)
                p = np.poly1d(z)
                x_line = np.linspace(x_16[mask_valid].min(), x_16[mask_valid].max(), 100)
                ax.plot(x_line, p(x_line), color=C_GOLD, linewidth=2, linestyle="--", alpha=0.7, label="Trend Line")

            # Label top-5 worst
            top5 = df_ilce.nlargest(5, mae_pct_col[0])
            ilce_name_col = [c for c in df_ilce.columns if "ilce" in c.lower()]
            if ilce_name_col:
                for _, r in top5.iterrows():
                    ax.annotate(str(r[ilce_name_col[0]])[:12],
                                (r[ilan_col[0]], r[mae_pct_col[0]]),
                                textcoords="offset points", xytext=(8, 5),
                                fontsize=8, color="#e0e0e0", fontweight="bold")

            from matplotlib.lines import Line2D as L2D
            h16 = [L2D([0],[0],marker='o',color='w',markerfacecolor=C_BLUE,markersize=8,label='Istanbul'),
                   L2D([0],[0],marker='o',color='w',markerfacecolor=C_ORANGE,markersize=8,label='Ankara'),
                   L2D([0],[0],marker='o',color='w',markerfacecolor=C_GREEN,markersize=8,label='Izmir')]
            ax.legend(handles=h16, fontsize=10)
            ax.set_xlabel("Number of Listings in District", fontsize=12)
            ax.set_ylabel("MAE Error Rate (%)", fontsize=12)
            ax.set_title("District-Level: Data Volume vs Error Rate — Reliability Analysis",
                         fontsize=13, fontweight="bold", color=C_GOLD, pad=12)
            ax.grid(True, alpha=0.3); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
            fig.tight_layout(); save(fig, "16_district_reliability_scatter.png")

    # ─── 17. Worst Neighborhoods Bar Chart ───
    mah_csv = ANALYSIS_DIR / "en_kotu_mahalleler_mae.csv"
    if mah_csv.exists():
        df_mah = pd.read_csv(mah_csv, encoding="utf-8-sig")
        df_mah.columns = [str(c).strip() for c in df_mah.columns]
        mae_col_m = [c for c in df_mah.columns if "mae" in c.lower() and "tl" in c.lower()]
        ilan_col_m = [c for c in df_mah.columns if "ilan" in c.lower() or "sayi" in c.lower()]
        ilce_col_m = [c for c in df_mah.columns if "ilce" in c.lower()]
        mah_col_m = [c for c in df_mah.columns if "mahalle" in c.lower()]
        il_col_m = [c for c in df_mah.columns if c.strip().lower() == "il"]

        if mae_col_m:
            # Filter: at least 3 listings
            if ilan_col_m:
                df_mah_f = df_mah[pd.to_numeric(df_mah[ilan_col_m[0]], errors="coerce") >= 3]
            else:
                df_mah_f = df_mah
            top15 = df_mah_f.nlargest(15, mae_col_m[0])

            fig, ax = plt.subplots(figsize=(14, 7))
            labels_17 = []
            for _, r in top15.iterrows():
                ilce_n = str(r.get(ilce_col_m[0], ""))[:12] if ilce_col_m else ""
                mah_n = str(r.get(mah_col_m[0], ""))[:14] if mah_col_m else ""
                il_n = str(r.get(il_col_m[0], ""))[:8] if il_col_m else ""
                labels_17.append(f"{ilce_n} / {mah_n}\n({il_n})")
            vals_17 = pd.to_numeric(top15[mae_col_m[0]], errors="coerce").values
            colors_17 = [city_color(c) for c in top15[il_col_m[0]]] if il_col_m else [C_BLUE]*len(top15)

            y_pos = range(len(labels_17))
            ax.barh(y_pos, vals_17/1e6, color=colors_17, edgecolor="white", height=0.65)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(labels_17, fontsize=9)
            ax.invert_yaxis()
            for i, v in enumerate(vals_17):
                ax.text(v/1e6 + vals_17.max()/1e6*0.01, i, f"{v/1e6:.2f}M TL", va="center", fontsize=9, fontweight="bold")
            ax.set_xlabel("MAE (Million TL)", fontsize=12)
            ax.set_title("Top 15 Worst-Performing Neighborhoods (min 3 listings)",
                         fontsize=14, fontweight="bold", color=C_GOLD, pad=12)
            ax.grid(axis="x", alpha=0.3); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
            fig.tight_layout(); save(fig, "17_worst_neighborhoods.png")

    # ─── 18. City × Price Segment Error Heatmap ───
    seg_csv = ANALYSIS_DIR / "fiyat_segmenti_mae_performansi.csv"
    if seg_csv.exists():
        # Build city×segment from predictions
        price_segments = [
            (0, 2e6, "<2M"), (2e6, 3e6, "2-3M"), (3e6, 5e6, "3-5M"),
            (5e6, 8e6, "5-8M"), (8e6, 12e6, "8-12M"), (12e6, 20e6, "12-20M"), (20e6, 1e12, "20M+")
        ]
        cities_u = sorted(df["Il"].dropna().unique(), key=_norm)
        heatmap_data = []
        for c in cities_u:
            row_vals = []
            for lo, hi, _ in price_segments:
                mask_h = (df["Il"] == c) & (y_true >= lo) & (y_true < hi)
                if mask_h.sum() > 0:
                    seg_mape = np.mean(pct_err[mask_h])
                    row_vals.append(seg_mape)
                else:
                    row_vals.append(np.nan)
            heatmap_data.append(row_vals)

        seg_labels = [s[2] for s in price_segments]
        hm_arr = np.array(heatmap_data)

        fig, ax = plt.subplots(figsize=(14, 5))
        im = ax.imshow(hm_arr, cmap="RdYlGn_r", aspect="auto", vmin=5, vmax=40)
        ax.set_xticks(range(len(seg_labels))); ax.set_xticklabels(seg_labels, fontsize=11)
        ax.set_yticks(range(len(cities_u))); ax.set_yticklabels(cities_u, fontsize=12)
        for i in range(len(cities_u)):
            for j in range(len(seg_labels)):
                v = hm_arr[i, j]
                if np.isfinite(v):
                    color = "white" if v > 25 else "black"
                    ax.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=11, fontweight="bold", color=color)
                else:
                    ax.text(j, i, "—", ha="center", va="center", fontsize=11, color="#999")
        fig.colorbar(im, ax=ax, shrink=0.8, label="MAPE (%)")
        ax.set_title("Error Rate Heatmap by City and Price Segment",
                     fontsize=14, fontweight="bold", color=C_GOLD, pad=15)
        ax.set_xlabel("Price Segment", fontsize=12)
        fig.tight_layout(); save(fig, "18_city_price_segment_heatmap.png")

    # ─── 19. Property Type: Data Volume + Error (Dual Axis) ───
    tipi_csv = ANALYSIS_DIR / "emlak_tipi_mae_performansi.csv"
    if tipi_csv.exists():
        df_tipi = pd.read_csv(tipi_csv, encoding="utf-8-sig")
        df_tipi.columns = [str(c).strip() for c in df_tipi.columns]
        tipi_name = [c for c in df_tipi.columns if "tipi" in c.lower()]
        tipi_ilan = [c for c in df_tipi.columns if "ilan" in c.lower() or "sayi" in c.lower()]
        tipi_pct = [c for c in df_tipi.columns if "yuzde" in c.lower() or "oran" in c.lower()]

        if tipi_name and tipi_ilan and tipi_pct:
            df_tipi = df_tipi.sort_values(tipi_ilan[0], ascending=False)
            names_19 = df_tipi[tipi_name[0]].astype(str).values
            counts_19 = pd.to_numeric(df_tipi[tipi_ilan[0]], errors="coerce").values
            errs_19 = pd.to_numeric(df_tipi[tipi_pct[0]], errors="coerce").values

            fig, ax1 = plt.subplots(figsize=(14, 6))
            x_19 = np.arange(len(names_19))
            w = 0.4

            # Left axis: listing count (bars)
            bars1 = ax1.bar(x_19 - w/2, counts_19, w, color=C_BLUE, alpha=0.8, label="Listing Count", edgecolor="white")
            ax1.set_ylabel("Number of Listings", fontsize=12, color=C_BLUE)
            ax1.tick_params(axis="y", labelcolor=C_BLUE)

            # Right axis: error rate (bars)
            ax2 = ax1.twinx()
            bars2 = ax2.bar(x_19 + w/2, errs_19, w, color=C_ORANGE, alpha=0.8, label="Error Rate (%)", edgecolor="white")
            ax2.set_ylabel("MAE Error Rate (%)", fontsize=12, color=C_ORANGE)
            ax2.tick_params(axis="y", labelcolor=C_ORANGE)

            # Value labels
            for b, v in zip(bars1, counts_19):
                if v > 0:
                    ax1.text(b.get_x()+b.get_width()/2, b.get_height()+max(counts_19)*0.01,
                             f"{int(v)}", ha="center", fontsize=8, fontweight="bold", color=C_BLUE)
            for b, v in zip(bars2, errs_19):
                if np.isfinite(v):
                    ax2.text(b.get_x()+b.get_width()/2, b.get_height()+max(errs_19)*0.01,
                             f"{v:.1f}%", ha="center", fontsize=8, fontweight="bold", color=C_ORANGE)

            ax1.set_xticks(x_19); ax1.set_xticklabels(names_19, rotation=35, ha="right", fontsize=10)
            ax1.set_title("Property Type: Data Volume and Model Error Rate",
                         fontsize=14, fontweight="bold", color=C_GOLD, pad=12)

            # Combined legend
            lines1, labels1 = ax1.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax1.legend(lines1+lines2, labels1+labels2, fontsize=10, loc="upper right")

            ax1.grid(axis="y", alpha=0.2); ax1.spines["top"].set_visible(False)
            fig.tight_layout(); save(fig, "19_property_type_dual_chart.png")

    print(f"\n{'='*65}")
    n = len(list(OUT_DIR.glob("*.png")))
    print(f"  TOTAL {n} CHARTS GENERATED: {OUT_DIR}")
    print(f"{'='*65}")

if __name__ == "__main__":
    main()
