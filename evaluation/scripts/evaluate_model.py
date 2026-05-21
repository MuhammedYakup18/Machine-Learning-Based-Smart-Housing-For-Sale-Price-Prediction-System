# evaluate_model.py
# train_model.py modelleri icin detayli tahmin hata analizi
# - En yuksek MAE hatasi olan ilk 150 ilan (mutlak hata)
# - En yuksek oransal hata olan ilk 150 ilan (yuzde hata)
# - Tum ilan detaylari (baslik, aciklama, lokasyon vs.) dahil

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import sys

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, median_absolute_error

# =========================
# AYARLAR
# =========================
BASE_DIR = Path(__file__).resolve().parent.parent.parent  # proje koku
import sys; sys.path.insert(0, str(BASE_DIR))
MODEL_PATH = BASE_DIR / "emlak_fiyat_model_ensemble_xgb_cat_3sehir.pkl"
EVAL_OUT = Path(__file__).resolve().parent.parent / "outputs"
OUT_DIR = EVAL_OUT / "analysis_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20
TOP_N = 150

# =========================
# train_model modulunu import et
# =========================
import train_model as eg6

# pickle class fix
import __main__ as _main
_main.EnsembleWithFeatures = eg6.EnsembleWithFeatures
_main.InferenceFeatureBuilder = eg6.InferenceFeatureBuilder
_main.XGBModelWithFeatures = eg6.XGBModelWithFeatures


def evaluate_all(y_true, y_pred, title="MODEL"):
    y_true = np.array(y_true, dtype=float)
    y_pred = np.maximum(np.array(y_pred, dtype=float), 0)

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    med = median_absolute_error(y_true, y_pred)
    mean_price = float(np.mean(y_true))
    norm_mae = (mae / mean_price * 100) if mean_price else np.nan

    # MAPE & MdAPE (per-listing percentage errors)
    ape = np.abs(y_true - y_pred) / np.where(y_true > 0, y_true, np.nan) * 100
    mape = float(np.nanmean(ape))
    mdape = float(np.nanmedian(ape))

    print(f"\n{'='*55}")
    print(f"  {title}")
    print(f"{'='*55}")
    print(f"MAE (Ortalama Mutlak Hata)    : {mae:,.0f} TL")
    print(f"Median AE (Ortanca Mutlak Hata): {med:,.0f} TL")
    print(f"RMSE (Kok Ort. Kare Hata)     : {rmse:,.0f} TL")
    print(f"R2 (Belirlilik Katsayisi)     : {r2:.4f}")
    print(f"Ortalama Fiyat                : {mean_price:,.0f} TL")
    print(f"Normalize MAE (MAE/Ort.Fiyat) : %{norm_mae:.2f}")
    print(f"MAPE (Ort. Yuzde Hata)        : %{mape:.2f}")
    print(f"MdAPE (Ortanca Yuzde Hata)    : %{mdape:.2f}")
    return mae, norm_mae


def report_by_city(df_pred):
    print("\n" + "="*60)
    print("  SEHIR BAZLI MAE HATA PERFORMANSI")
    print("="*60)
    rows = []
    for city, g in df_pred.groupby("Il"):
        mae = g["MAE_Mutlak_Hata_TL"].mean()
        med = g["MAE_Mutlak_Hata_TL"].median()
        mean_price = g["Gercek_Fiyat_TL"].mean()
        mae_pct = (mae / mean_price * 100) if mean_price else np.nan
        rows.append({"Sehir": city, "Ilan_Sayisi": len(g),
                      "MAE_Ortalama_Hata_TL": mae, "Ortanca_Hata_TL": med,
                      "Ortalama_Fiyat_TL": mean_price, "MAE_Hata_Orani_Yuzde": mae_pct})
        print(f"  {city:10s} | n={len(g):4d} | MAE Hata={mae:,.0f} TL (%{mae_pct:.1f}) | Ortanca Hata={med:,.0f}")
    out = pd.DataFrame(rows).sort_values("MAE_Hata_Orani_Yuzde", ascending=False)
    out.to_csv(OUT_DIR / "sehir_bazli_mae_performansi.csv", index=False, encoding="utf-8-sig")
    return out


def report_by_price_segment(df_pred):
    print("\n" + "="*60)
    print("  FIYAT SEGMENTI BAZLI MAE HATA PERFORMANSI")
    print("="*60)
    bins = [0, 2e6, 3e6, 5e6, 8e6, 12e6, 20e6, 40e6, 100e6]
    labels = ["<2M", "2-3M", "3-5M", "5-8M", "8-12M", "12-20M", "20-40M", ">40M"]
    df_pred["fiyat_seg"] = pd.cut(df_pred["Gercek_Fiyat_TL"], bins=bins, labels=labels)

    rows = []
    for seg, g in df_pred.groupby("fiyat_seg", observed=True):
        if len(g) == 0:
            continue
        mae = g["MAE_Mutlak_Hata_TL"].mean()
        med = g["MAE_Mutlak_Hata_TL"].median()
        mean_price = g["Gercek_Fiyat_TL"].mean()
        mae_pct = (mae / mean_price * 100) if mean_price else np.nan
        rows.append({"Fiyat_Segmenti": seg, "Ilan_Sayisi": len(g),
                      "MAE_Ortalama_Hata_TL": mae, "Ortanca_Hata_TL": med,
                      "Ortalama_Fiyat_TL": mean_price, "MAE_Hata_Orani_Yuzde": mae_pct})
        print(f"  {str(seg):8s} | n={len(g):4d} | MAE Hata={mae:,.0f} TL (%{mae_pct:.1f}) | Ortanca={med:,.0f}")

    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "fiyat_segmenti_mae_performansi.csv", index=False, encoding="utf-8-sig")
    return out


def report_by_ilce(df_pred, min_count=5):
    print("\n" + "="*60)
    print(f"  EN KOTU ILCELER - MAE HATA SIRALAMASINA GORE (min {min_count} ilan)")
    print("="*60)
    if "Ilce" not in df_pred.columns:
        return

    g = df_pred.groupby(["Il", "Ilce"], dropna=False).agg(
        Ilan_Sayisi=("MAE_Mutlak_Hata_TL", "count"),
        MAE_Ortalama_Hata_TL=("MAE_Mutlak_Hata_TL", "mean"),
        Ortanca_Hata_TL=("MAE_Mutlak_Hata_TL", "median"),
        Ortalama_Fiyat_TL=("Gercek_Fiyat_TL", "mean"),
        MAE_Hata_Orani_Yuzde=("Oransal_Hata_Yuzde", "mean")
    ).reset_index()
    g = g[g["Ilan_Sayisi"] >= min_count].sort_values("MAE_Ortalama_Hata_TL", ascending=False)

    for _, row in g.head(25).iterrows():
        print(f"  {row['Il']:10s} / {row['Ilce']:20s} | n={row['Ilan_Sayisi']:3.0f} | MAE Hata={row['MAE_Ortalama_Hata_TL']:,.0f} (%{row['MAE_Hata_Orani_Yuzde']:.1f})")

    g.to_csv(OUT_DIR / "en_kotu_ilceler_mae.csv", index=False, encoding="utf-8-sig")
    return g


def report_by_tipi(df_pred):
    print("\n" + "="*60)
    print("  EMLAK TIPI BAZLI MAE HATA PERFORMANSI")
    print("="*60)
    if "Tipi" not in df_pred.columns:
        return

    g = df_pred.groupby("Tipi", dropna=False).agg(
        Ilan_Sayisi=("MAE_Mutlak_Hata_TL", "count"),
        MAE_Ortalama_Hata_TL=("MAE_Mutlak_Hata_TL", "mean"),
        Ortanca_Hata_TL=("MAE_Mutlak_Hata_TL", "median"),
        Ortalama_Fiyat_TL=("Gercek_Fiyat_TL", "mean"),
        MAE_Hata_Orani_Yuzde=("Oransal_Hata_Yuzde", "mean")
    ).reset_index().sort_values("MAE_Ortalama_Hata_TL", ascending=False)

    for _, row in g.iterrows():
        print(f"  {str(row['Tipi']):15s} | n={row['Ilan_Sayisi']:4.0f} | MAE Hata={row['MAE_Ortalama_Hata_TL']:,.0f} (%{row['MAE_Hata_Orani_Yuzde']:.1f})")

    g.to_csv(OUT_DIR / "emlak_tipi_mae_performansi.csv", index=False, encoding="utf-8-sig")
    return g


def report_by_tapu(df_pred):
    print("\n" + "="*60)
    print("  TAPU DURUMU BAZLI MAE HATA PERFORMANSI")
    print("="*60)
    if "Tapu Durumu" not in df_pred.columns:
        return

    g = df_pred.groupby("Tapu Durumu", dropna=False).agg(
        Ilan_Sayisi=("MAE_Mutlak_Hata_TL", "count"),
        MAE_Ortalama_Hata_TL=("MAE_Mutlak_Hata_TL", "mean"),
        Ortanca_Hata_TL=("MAE_Mutlak_Hata_TL", "median"),
        Ortalama_Fiyat_TL=("Gercek_Fiyat_TL", "mean"),
        MAE_Hata_Orani_Yuzde=("Oransal_Hata_Yuzde", "mean")
    ).reset_index().sort_values("MAE_Ortalama_Hata_TL", ascending=False)

    for _, row in g.iterrows():
        print(f"  {str(row['Tapu Durumu']):20s} | n={row['Ilan_Sayisi']:4.0f} | MAE Hata={row['MAE_Ortalama_Hata_TL']:,.0f} (%{row['MAE_Hata_Orani_Yuzde']:.1f})")

    g.to_csv(OUT_DIR / "tapu_durumu_mae_performansi.csv", index=False, encoding="utf-8-sig")
    return g


def report_by_m2_segment(df_pred):
    print("\n" + "="*60)
    print("  NET M2 SEGMENTI BAZLI MAE HATA PERFORMANSI")
    print("="*60)
    if "Net_m2" not in df_pred.columns:
        return

    bins = [0, 50, 80, 100, 120, 150, 200, 300, 1001]
    labels = ["<50m2", "50-80m2", "80-100m2", "100-120m2", "120-150m2", "150-200m2", "200-300m2", ">300m2"]
    df_pred["m2_seg"] = pd.cut(pd.to_numeric(df_pred["Net_m2"], errors="coerce"), bins=bins, labels=labels)

    rows = []
    for seg, g in df_pred.groupby("m2_seg", observed=True):
        if len(g) == 0:
            continue
        mae = g["MAE_Mutlak_Hata_TL"].mean()
        mean_price = g["Gercek_Fiyat_TL"].mean()
        mae_pct = (mae / mean_price * 100) if mean_price else np.nan
        rows.append({"m2_Segmenti": seg, "Ilan_Sayisi": len(g),
                      "MAE_Ortalama_Hata_TL": mae, "Ortalama_Fiyat_TL": mean_price,
                      "MAE_Hata_Orani_Yuzde": mae_pct})
        print(f"  {str(seg):10s} | n={len(g):4d} | MAE Hata={mae:,.0f} TL (%{mae_pct:.1f})")

    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "m2_segmenti_mae_performansi.csv", index=False, encoding="utf-8-sig")
    return out


def report_worst_mahalle(df_pred, min_count=3):
    print("\n" + "="*60)
    print(f"  EN KOTU MAHALLELER - MAE HATA SIRALAMASINA GORE (min {min_count} ilan)")
    print("="*60)
    if "Mahalle" not in df_pred.columns:
        return

    g = df_pred.groupby(["Il", "Ilce", "Mahalle"], dropna=False).agg(
        Ilan_Sayisi=("MAE_Mutlak_Hata_TL", "count"),
        MAE_Ortalama_Hata_TL=("MAE_Mutlak_Hata_TL", "mean"),
        Ortalama_Fiyat_TL=("Gercek_Fiyat_TL", "mean"),
        MAE_Hata_Orani_Yuzde=("Oransal_Hata_Yuzde", "mean")
    ).reset_index()
    g = g[g["Ilan_Sayisi"] >= min_count].sort_values("MAE_Ortalama_Hata_TL", ascending=False)

    for _, row in g.head(25).iterrows():
        print(f"  {row['Il']:10s} / {row['Ilce']:15s} / {str(row['Mahalle']):15s} | n={row['Ilan_Sayisi']:3.0f} | MAE Hata={row['MAE_Ortalama_Hata_TL']:,.0f} (%{row['MAE_Hata_Orani_Yuzde']:.1f})")

    g.to_csv(OUT_DIR / "en_kotu_mahalleler_mae.csv", index=False, encoding="utf-8-sig")
    return g


def report_overunder_by_city(df_pred):
    print("\n" + "="*60)
    print("  SEHIR BAZLI ASIRI/DUSUK TAHMIN ANALIZI")
    print("="*60)
    for city, g in df_pred.groupby("Il"):
        over = (g["Tahmin_Yonu"] == "ASIRI_TAHMIN").sum()
        under = (g["Tahmin_Yonu"] == "DUSUK_TAHMIN").sum()
        mean_signed = (g["Tahmin_Fiyat_TL"] - g["Gercek_Fiyat_TL"]).mean()
        direction = "ASIRI TAHMIN" if mean_signed > 0 else "DUSUK TAHMIN"
        print(f"  {city:10s} | Asiri: {over:4d} | Dusuk: {under:4d} | Ort.Sapma: {mean_signed:+,.0f} TL ({direction})")


def report_error_vs_features(df_pred):
    print("\n" + "="*60)
    print("  MAE HATA - OZELLIK KORELASYONU")
    print("="*60)

    numeric_cols = ["Net_m2", "Brut_m2", "Oda_sayi", "Banyo_sayi",
                    "Bina_yas_yil", "Bina_kat_sayisi", "Kat_ordinal"]

    rows = []
    for col in numeric_cols:
        if col not in df_pred.columns:
            continue
        vals = pd.to_numeric(df_pred[col], errors="coerce")
        valid = vals.notna()
        if valid.sum() < 50:
            continue
        corr = vals[valid].corr(df_pred.loc[valid, "MAE_Mutlak_Hata_TL"])
        rows.append({"Ozellik": col, "MAE_Hata_ile_Korelasyon": corr})
        print(f"  {col:20s} | Korelasyon(MAE Hata) = {corr:+.4f}")

    if rows:
        pd.DataFrame(rows).to_csv(OUT_DIR / "hata_ozellik_korelasyonu.csv", index=False, encoding="utf-8-sig")


def _print_top_analysis(top, title, top_n, sort_col):
    """Top N ilan analiz ciktisi."""
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"  (Toplam {top_n} ilan)")
    print(f"{'='*70}")

    print(f"\n  MAE Hata Istatistikleri:")
    print(f"    Min Mutlak Hata    : {top['MAE_Mutlak_Hata_TL'].min():,.0f} TL")
    print(f"    Max Mutlak Hata    : {top['MAE_Mutlak_Hata_TL'].max():,.0f} TL")
    print(f"    Ort Mutlak Hata    : {top['MAE_Mutlak_Hata_TL'].mean():,.0f} TL")
    print(f"    Ortanca Mutlak Hata: {top['MAE_Mutlak_Hata_TL'].median():,.0f} TL")
    print(f"    Ort Oransal Hata   : %{top['Oransal_Hata_Yuzde'].mean():.1f}")

    # Yon
    dir_counts = top["Tahmin_Yonu"].value_counts()
    print(f"\n  Tahmin Yonu:")
    for d, c in dir_counts.items():
        label = "Asiri Tahmin (model yuksek tahmin etti)" if d == "ASIRI_TAHMIN" else "Dusuk Tahmin (model dusuk tahmin etti)"
        print(f"    {label}: {c} ilan (%{c/top_n*100:.1f})")

    # Sehir
    if "Il" in top.columns:
        print(f"\n  Sehir Dagilimi:")
        for city, cnt in top["Il"].value_counts().items():
            print(f"    {city}: {cnt} ilan (%{cnt/top_n*100:.1f})")

    # Ilce top 20
    if "Ilce" in top.columns:
        print(f"\n  Ilce Dagilimi (en cok hata yapilan ilk 20 ilce):")
        ilce_counts = top.groupby(["Il", "Ilce"]).size().sort_values(ascending=False).head(20)
        for (il, ilce), cnt in ilce_counts.items():
            subset = top[(top["Il"] == il) & (top["Ilce"] == ilce)]
            print(f"    {il} / {ilce}: {cnt} ilan, Ort.MAE Hata={subset['MAE_Mutlak_Hata_TL'].mean():,.0f}")

    # Tipi
    if "Tipi" in top.columns:
        print(f"\n  Emlak Tipi Dagilimi:")
        for tipi, cnt in top["Tipi"].value_counts().items():
            print(f"    {tipi}: {cnt} ilan (%{cnt/top_n*100:.1f})")

    # Tapu
    if "Tapu Durumu" in top.columns:
        print(f"\n  Tapu Durumu Dagilimi:")
        for tapu, cnt in top["Tapu Durumu"].value_counts().items():
            print(f"    {tapu}: {cnt} ilan (%{cnt/top_n*100:.1f})")

    # m2
    if "Net_m2" in top.columns:
        net_m2 = pd.to_numeric(top["Net_m2"], errors="coerce")
        print(f"\n  Net m2 Istatistikleri:")
        print(f"    Min : {net_m2.min():.0f} m2")
        print(f"    Max : {net_m2.max():.0f} m2")
        print(f"    Ort : {net_m2.mean():.0f} m2")
        big_m2 = (net_m2 >= 200).sum()
        print(f"    >= 200 m2: {big_m2} ilan (%{big_m2/top_n*100:.1f})")

    # Ilk 20 detay
    print(f"\n  Ilk 20 ilan detay:")
    print(f"  {'#':>3s} | {'Sehir':10s} | {'Ilce':18s} | {'Tipi':12s} | {'Gercek Fiyat':>14s} | {'Tahmin Fiyat':>14s} | {'MAE Hata':>14s} | {'Hata%':>6s} | {'m2':>5s} | {'Oda':>3s} | {'Yon':>12s}")
    print("  " + "-"*135)
    for i, (_, row) in enumerate(top.head(20).iterrows()):
        il = str(row.get("Il", "?"))[:10]
        ilce = str(row.get("Ilce", "?"))[:18]
        tipi = str(row.get("Tipi", "?"))[:12]
        gercek = f"{row['Gercek_Fiyat_TL']:,.0f}"
        tahmin = f"{row['Tahmin_Fiyat_TL']:,.0f}"
        hata = f"{row['MAE_Mutlak_Hata_TL']:,.0f}"
        pct = f"%{row['Oransal_Hata_Yuzde']:.1f}"
        m2 = f"{float(row.get('Net_m2', 0)):.0f}" if pd.notna(row.get("Net_m2")) else "?"
        oda = f"{float(row.get('Oda_sayi', 0)):.0f}" if pd.notna(row.get("Oda_sayi")) else "?"
        yon = str(row.get("Tahmin_Yonu", "?"))[:12]
        print(f"  {i+1:3d} | {il:10s} | {ilce:18s} | {tipi:12s} | {gercek:>14s} | {tahmin:>14s} | {hata:>14s} | {pct:>6s} | {m2:>5s} | {oda:>3s} | {yon:>12s}")


def main():
    if not MODEL_PATH.exists():
        print(f"[HATA] Model bulunamadi: {MODEL_PATH}")
        print("[INFO] Once train_model.py'yi calistirarak modeli egitmelisiniz.")
        sys.exit(1)

    print("="*70)
    print("  DETAYLI MAE HATA ANALIZ RAPORU (train_model.py)")
    print("="*70)

    # ==============================
    # 1. HAM VERİYİ DE YUKLE (tum detaylar icin)
    # ==============================
    print("\n[INFO] Ham CSV verileri yukleniyor (ilan detaylari icin)...")
    raw_files = [
        ("Istanbul", BASE_DIR / "istanbul_merged_all.csv"),
        ("Ankara",   BASE_DIR / "ankara_merged_all.csv"),
        ("Izmir",    BASE_DIR / "izmir_merged_all.csv"),
    ]
    raw_dfs = []
    for city, path in raw_files:
        rdf = eg6.read_csv_robust(path)
        rdf.columns = [str(c).strip() for c in rdf.columns]
        rdf = rdf.loc[:, ~rdf.columns.duplicated(keep="first")]
        rdf["Il_raw"] = city
        raw_dfs.append(rdf)
    df_raw_all = pd.concat(raw_dfs, ignore_index=True, sort=False)
    print(f"[INFO] Ham veri toplam: {len(df_raw_all)} satir")

    # ==============================
    # 2. ISLENMI VERIYI YUKLE (model icin)
    # ==============================
    print("[INFO] Islenmi veri yukleniyor (train_model pipeline)...")
    df = eg6.load_all_cities()
    X, y_tl = eg6.build_X_y(df)
    X, y_tl = eg6.remove_outliers(X, y_tl, max_price=55_000_000, max_net_m2=1000)
    X = X.reset_index(drop=True)
    y_tl = y_tl.reset_index(drop=True)

    # Ayni split
    il_series = X["Il"].astype(str)
    idx = np.arange(len(X))
    train_idx, test_idx = train_test_split(
        idx, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=il_series
    )

    X_test = X.iloc[test_idx].copy()
    y_test = y_tl.iloc[test_idx].copy()
    print(f"[INFO] Test seti: {len(X_test)} ilan")

    # ==============================
    # 3. MODEL YUKLE VE TAHMIN YAP
    # ==============================
    print("[INFO] Model yukleniyor...")
    ens = joblib.load(MODEL_PATH)
    print(f"[OK] Model yuklendi: {MODEL_PATH}")

    print("[INFO] Tahmin aliniyor...")
    y_pred = ens.predict(X_test)
    y_pred = np.maximum(np.array(y_pred, dtype=float), 0)

    # ==============================
    # 4. SONUC DATAFRAME OLUSTUR (aciklayici basliklar)
    # ==============================
    df_pred = X_test.copy()
    df_pred["Gercek_Fiyat_TL"] = y_test.values
    df_pred["Tahmin_Fiyat_TL"] = y_pred
    df_pred["MAE_Mutlak_Hata_TL"] = (df_pred["Gercek_Fiyat_TL"] - df_pred["Tahmin_Fiyat_TL"]).abs()
    df_pred["Oransal_Hata_Yuzde"] = df_pred["MAE_Mutlak_Hata_TL"] / df_pred["Gercek_Fiyat_TL"].replace(0, np.nan) * 100
    df_pred["Tahmin_Yonu"] = np.where(
        df_pred["Tahmin_Fiyat_TL"] > df_pred["Gercek_Fiyat_TL"],
        "ASIRI_TAHMIN", "DUSUK_TAHMIN"
    )
    df_pred["Fark_TL"] = df_pred["Tahmin_Fiyat_TL"] - df_pred["Gercek_Fiyat_TL"]

    # Tum tahminleri kaydet
    df_pred.to_csv(OUT_DIR / "tum_test_tahminleri.csv", index=False, encoding="utf-8-sig")
    print(f"[OK] Tum tahminler kaydedildi: {OUT_DIR / 'tum_test_tahminleri.csv'}")

    # ==============================
    # 5. HAM DETAYLARI EKLE (baslik, aciklama vs.)
    # ==============================
    # Ham verideki onemli sutunlar
    raw_detail_cols = []
    for c in df_raw_all.columns:
        raw_detail_cols.append(c)

    # Ham veri indeks eşleştirmesi yapmak zor olduğu için,
    # Fiyat + Net_m2 + Il + Ilce + Mahalle üzerinden merge yapalım
    # (tam eşleşme garantisi yok ama çoğu ilan yeterli)
    merge_keys_raw = []
    merge_keys_pred = []

    # Raw veride fiyat parse et
    if "Fiyat" in df_raw_all.columns:
        df_raw_all["_raw_fiyat"] = df_raw_all["Fiyat"].apply(eg6.clean_price_to_int)
        df_raw_all["_raw_fiyat"] = pd.to_numeric(df_raw_all["_raw_fiyat"], errors="coerce")
    elif "Fiyat_TL" in df_raw_all.columns:
        df_raw_all["_raw_fiyat"] = pd.to_numeric(df_raw_all["Fiyat_TL"], errors="coerce")

    if "Net Metrekare" in df_raw_all.columns:
        df_raw_all["_raw_net_m2"] = df_raw_all["Net Metrekare"].apply(eg6.extract_number)

    # Ham detay sutunlari (baslik, aciklama vs.)
    ham_detail_names = [c for c in df_raw_all.columns if c not in ["_raw_fiyat", "_raw_net_m2", "Il_raw"]]

    # ==============================
    # 6. RAPORLAR
    # ==============================
    evaluate_all(y_test, y_pred, title="STACKING ENSEMBLE - TEST SETI MAE HATA PERFORMANSI")

    report_by_city(df_pred)
    report_by_price_segment(df_pred)
    report_by_m2_segment(df_pred)
    report_by_tipi(df_pred)
    report_by_tapu(df_pred)
    report_by_ilce(df_pred)
    report_worst_mahalle(df_pred)
    report_overunder_by_city(df_pred)
    report_error_vs_features(df_pred)

    # ==============================
    # 7. TOP 150: EN YUKSEK MUTLAK MAE HATASI
    # ==============================
    top_abs = df_pred.sort_values("MAE_Mutlak_Hata_TL", ascending=False).head(TOP_N).copy()
    _print_top_analysis(top_abs,
                        f"EN YUKSEK MUTLAK MAE HATASI OLAN ILK {TOP_N} ILAN",
                        TOP_N, "MAE_Mutlak_Hata_TL")

    # Ham detaylari merge et (fiyat + m2 ile eslestir)
    top_abs_with_raw = _merge_raw_details(top_abs, df_raw_all)
    top_abs_with_raw.to_csv(OUT_DIR / f"top{TOP_N}_en_yuksek_mutlak_mae_hatasi.csv",
                             index=False, encoding="utf-8-sig")
    print(f"\n  [OK] Kaydedildi: {OUT_DIR / f'top{TOP_N}_en_yuksek_mutlak_mae_hatasi.csv'}")

    # ==============================
    # 8. TOP 150: EN YUKSEK ORANSAL HATA
    # ==============================
    top_pct = df_pred.sort_values("Oransal_Hata_Yuzde", ascending=False).head(TOP_N).copy()
    _print_top_analysis(top_pct,
                        f"EN YUKSEK ORANSAL MAE HATASI (%) OLAN ILK {TOP_N} ILAN",
                        TOP_N, "Oransal_Hata_Yuzde")

    top_pct_with_raw = _merge_raw_details(top_pct, df_raw_all)
    top_pct_with_raw.to_csv(OUT_DIR / f"top{TOP_N}_en_yuksek_oransal_mae_hatasi.csv",
                             index=False, encoding="utf-8-sig")
    print(f"\n  [OK] Kaydedildi: {OUT_DIR / f'top{TOP_N}_en_yuksek_oransal_mae_hatasi.csv'}")

    print(f"\n{'='*70}")
    print(f"  TUM RAPORLAR KAYDEDILDI: {OUT_DIR}")
    print(f"{'='*70}")


def _merge_raw_details(top_df, df_raw_all):
    """
    Top N ilanlarini ham CSV verileriyle eslestirerek
    baslik, aciklama, lokasyon vs. tum detaylari ekle.
    """
    result = top_df.copy()

    # Tahmin sonuc sutunlari en basa gelsin
    priority_cols = ["Gercek_Fiyat_TL", "Tahmin_Fiyat_TL", "MAE_Mutlak_Hata_TL",
                     "Oransal_Hata_Yuzde", "Tahmin_Yonu", "Fark_TL"]

    # Merge: Fiyat + Net_m2 üzerinden
    if "_raw_fiyat" in df_raw_all.columns and "_raw_net_m2" in df_raw_all.columns:
        # Ham detay sutunlari
        raw_cols_to_add = [c for c in df_raw_all.columns
                           if c not in result.columns
                           and c not in ["_raw_fiyat", "_raw_net_m2", "Il_raw"]
                           and not c.startswith("__")]

        if raw_cols_to_add:
            # Her top ilan icin en yakin ham kaydi bul
            raw_details_list = []
            for idx, row in result.iterrows():
                fiyat = row.get("Gercek_Fiyat_TL", np.nan)
                net_m2 = pd.to_numeric(row.get("Net_m2", np.nan), errors="coerce")

                if pd.notna(fiyat) and pd.notna(net_m2):
                    mask = (df_raw_all["_raw_fiyat"] == fiyat) & (df_raw_all["_raw_net_m2"] == net_m2)
                    matches = df_raw_all[mask]
                    if len(matches) > 0:
                        raw_row = matches.iloc[0]
                        raw_details_list.append({c: raw_row.get(c, "") for c in raw_cols_to_add})
                    else:
                        raw_details_list.append({c: "" for c in raw_cols_to_add})
                else:
                    raw_details_list.append({c: "" for c in raw_cols_to_add})

            raw_df = pd.DataFrame(raw_details_list, index=result.index)
            result = pd.concat([result, raw_df], axis=1)

    # Sutun siralamasi: once tahmin sonuclari, sonra il/ilce/mahalle, sonra ham detaylar
    first_cols = [c for c in priority_cols if c in result.columns]
    location_cols = [c for c in ["Il", "Ilce", "Mahalle"] if c in result.columns]
    basic_cols = [c for c in ["Tipi", "Tapu Durumu", "Net_m2", "Brut_m2", "Oda_sayi",
                               "Banyo_sayi", "Bina_yas_yil", "Bina_kat_sayisi", "Kat_ordinal"]
                  if c in result.columns]
    remaining = [c for c in result.columns if c not in first_cols + location_cols + basic_cols]
    ordered = first_cols + location_cols + basic_cols + remaining

    return result[ordered]


if __name__ == "__main__":
    main()
