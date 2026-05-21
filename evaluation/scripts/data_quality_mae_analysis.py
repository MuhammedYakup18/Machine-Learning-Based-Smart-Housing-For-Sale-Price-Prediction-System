"""
Veri Kalitesi ve MAE-Risk Analiz Scripti
=========================================
CSV dosyalarını ve mevcut filtreleri analiz ederek MAE'yi düşürebilecek
potansiyel anormallikleri, kırpılabilecek ilan kümelerini ve hataları tespit eder.
BU SCRIPT CSV DOSYALARINDA HİÇBİR DEĞİŞİKLİK YAPMAZ - SADECE OKUR VE ANALİZ EDER.

NOT: Bu script, eğitim pipeline'ındaki final veri setini birebir üretmez.
Buradaki filtreler keşifsel (exploratory) amaçlıdır. Gerçek eğitim/değerlendirme
pipeline'ı train_model.py ve evaluate_model.py içinde uygulanır.
"""

import os
import re
import warnings
import numpy as np
import pandas as pd
from pathlib import Path

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent.parent.parent  # proje koku
import sys as _sys
DQ_OUT = Path(__file__).resolve().parent.parent / "outputs" / "data_quality"
DQ_OUT.mkdir(parents=True, exist_ok=True)

class _TeeWriter:
    def __init__(self, terminal, logfile):
        self.terminal = terminal
        self.logfile = logfile
    def write(self, msg):
        self.terminal.write(msg)
        self.logfile.write(msg)
    def flush(self):
        self.terminal.flush()
        self.logfile.flush()

_report_fh = open(DQ_OUT / "data_quality_report.txt", "w", encoding="utf-8")
_original_stdout = _sys.stdout
_sys.stdout = _TeeWriter(_original_stdout, _report_fh)
_dq = {}  # filtre adim sayaclari

# =========================================================
# CSV OKUMA (train_model'den alınmış)
# =========================================================
def read_csv_robust(fp):
    encodings = ["utf-8-sig", "utf-8", "cp1254", "latin1"]
    for enc in encodings:
        try:
            return pd.read_csv(fp, encoding=enc, low_memory=False)
        except:
            try:
                return pd.read_csv(fp, encoding=enc, engine="python", on_bad_lines="skip", low_memory=False)
            except:
                pass
    raise RuntimeError(f"Dosya okunamadi: {fp}")


def clean_price_to_int(val):
    if pd.isna(val):
        return np.nan
    s_val = str(val)
    if ">" in s_val or "anasayfa" in s_val.lower() or "satılık" in s_val.lower():
        return np.nan
    digits = re.sub(r"[^0-9]", "", s_val)
    if digits == "":
        return np.nan
    return int(digits)


def extract_number(val):
    if pd.isna(val):
        return np.nan
    nums = re.findall(r"\d+", str(val))
    return float(nums[0]) if nums else np.nan


def parse_oda_sayisi(val):
    if pd.isna(val):
        return np.nan
    s = str(val).strip().lower()
    if "stüdyo" in s or "studio" in s:
        return 1.0
    s_norm = s.replace(",", ".")
    if "+" in s_norm:
        parts = s_norm.split("+")
        total = 0.0
        for p in parts:
            p = p.strip()
            if p:
                try:
                    total += float(p)
                except ValueError:
                    nums = re.findall(r"\d+\.?\d*", p)
                    if nums:
                        total += float(nums[0])
        return total if total > 0 else np.nan
    nums = re.findall(r"\d+\.?\d*", s_norm)
    if not nums:
        return np.nan
    return float(nums[0])


# =========================================================
# VERİ YÜKLEME
# =========================================================
print("=" * 80)
print("MAE DÜŞÜRME ANALİZ RAPORU")
print("=" * 80)

files = [
    ("İstanbul", BASE_DIR / "istanbul_merged_all.csv"),
    ("Ankara",   BASE_DIR / "ankara_merged_all.csv"),
    ("İzmir",    BASE_DIR / "izmir_merged_all.csv"),
]

dfs = []
for city, path in files:
    df = read_csv_robust(path)
    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[:, ~df.columns.duplicated(keep="first")]
    df["Il"] = city
    dfs.append(df)
    print(f"[INFO] {city} yüklendi. Satır: {len(df)}")

df_all = pd.concat(dfs, ignore_index=True, sort=False)
print(f"\n[INFO] Toplam ham satır: {len(df_all)}")

# =========================================================
# TEMEL PARSE
# =========================================================
# Fiyat
if "Fiyat_TL" not in df_all.columns:
    if "Fiyat" in df_all.columns:
        df_all["Fiyat_TL"] = df_all["Fiyat"].apply(clean_price_to_int)
    else:
        print("[HATA] Fiyat kolonu bulunamadı!")
        exit()
df_all["Fiyat_TL"] = pd.to_numeric(df_all["Fiyat_TL"], errors="coerce")

# m2
if "Net Metrekare" in df_all.columns:
    df_all["Net_m2"] = df_all["Net Metrekare"].apply(extract_number)
else:
    df_all["Net_m2"] = np.nan

if "Brüt Metrekare" in df_all.columns:
    df_all["Brut_m2"] = df_all["Brüt Metrekare"].apply(extract_number)
else:
    df_all["Brut_m2"] = np.nan

if "Oda Sayısı" in df_all.columns:
    df_all["Oda_sayi"] = df_all["Oda Sayısı"].apply(parse_oda_sayisi)

# Fiyat/m2
df_all["Fiyat_m2"] = df_all["Fiyat_TL"] / df_all["Net_m2"]

# İlce / Mahalle
if "Ilce" not in df_all.columns and "Lokasyon" in df_all.columns:
    def parse_loc(loc):
        if pd.isna(loc):
            return None, None, None
        s = str(loc).replace(" - ", ",")
        parts = [p.strip() for p in s.split(",") if p.strip()]
        il = ilce = mahalle = None
        if len(parts) >= 3:
            il, ilce, mahalle = parts[0], parts[1], parts[2]
        elif len(parts) == 2:
            il, ilce = parts[0], parts[1]
        elif len(parts) == 1:
            il = parts[0]
        return il, ilce, mahalle
    
    loc_parts = df_all["Lokasyon"].apply(lambda x: pd.Series(parse_loc(x)))
    loc_parts.columns = ["Il_loc", "Ilce_loc", "Mahalle_loc"]
    if "Ilce" not in df_all.columns:
        df_all["Ilce"] = loc_parts["Ilce_loc"]
    if "Mahalle" not in df_all.columns:
        df_all["Mahalle"] = loc_parts["Mahalle_loc"]

# Tipi
if "Tipi" in df_all.columns:
    df_all["Tipi"] = df_all["Tipi"].astype(str).str.strip()

if "Tapu Durumu" in df_all.columns:
    df_all["Tapu Durumu"] = df_all["Tapu Durumu"].astype(str).str.strip()

# =========================================================
# METRİK: Mevcut filtreler sonrası veriyi oluştur
# (train_model ile aynı mantık)
# =========================================================
print("\n" + "=" * 80)
print("BÖLÜM 1: MEVCUT FİLTRELER SONRASI VERİ DURUMU")
print("=" * 80)

df_filtered = df_all.copy()

n_before = len(df_filtered)
df_filtered = df_filtered[df_filtered["Fiyat_TL"] >= 400_000]
_dq["removed_price_400k"] = n_before - len(df_filtered)
print(f"Fiyat_TL >= 400K filtresi: {n_before} -> {len(df_filtered)} ({_dq['removed_price_400k']} kırpıldı)")

n_before = len(df_filtered)
df_filtered = df_filtered[df_filtered["Fiyat_m2"] >= 6_000]
_dq["removed_fm2_6k"] = n_before - len(df_filtered)
print(f"Fiyat_m2 >= 6000 filtresi: {n_before} -> {len(df_filtered)} ({_dq['removed_fm2_6k']} kırpıldı)")

n_before = len(df_filtered)
df_filtered = df_filtered.dropna(subset=["Fiyat_TL", "Net_m2"])
df_filtered = df_filtered[df_filtered["Fiyat_TL"] > 0]
df_filtered = df_filtered[df_filtered["Net_m2"] > 0]
_dq["removed_na"] = n_before - len(df_filtered)
print(f"NA/0 temizliği: {n_before} -> {len(df_filtered)} ({_dq['removed_na']} kırpıldı)")

n_before = len(df_filtered)
q1 = df_filtered["Fiyat_TL"].quantile(0.01)
q99 = df_filtered["Fiyat_TL"].quantile(0.99)
df_filtered = df_filtered[(df_filtered["Fiyat_TL"] >= q1) & (df_filtered["Fiyat_TL"] <= q99)]
fm2_q99 = df_filtered["Fiyat_m2"].quantile(0.99)
df_filtered = df_filtered[df_filtered["Fiyat_m2"] <= fm2_q99]
_dq["removed_percentile"] = n_before - len(df_filtered)
print(f"Percentile (1%-99%) temizliği: {n_before} -> {len(df_filtered)} ({_dq['removed_percentile']} kırpıldı)")

n_before = len(df_filtered)
net_m2_mask = (df_filtered["Net_m2"] <= 1000) | df_filtered["Net_m2"].isna()
df_filtered = df_filtered[net_m2_mask]
_dq["removed_m2_1000"] = n_before - len(df_filtered)
print(f"Net_m2 <= 1000 filtresi: {n_before} -> {len(df_filtered)} ({_dq['removed_m2_1000']} kırpıldı)")

_dq["removed_bina"] = 0
if "Tipi" in df_filtered.columns:
    n_bina = (df_filtered["Tipi"].str.lower() == "bina").sum()
    df_filtered = df_filtered[df_filtered["Tipi"].str.lower() != "bina"]
    _dq["removed_bina"] = n_bina
    print(f"Tipi=Bina kırpıldı: {n_bina}")

_dq["removed_hisseli"] = 0
if "Tapu Durumu" in df_filtered.columns:
    hisseli_mask = df_filtered["Tapu Durumu"].str.lower().str.contains("hisseli", na=False)
    n_hisseli = hisseli_mask.sum()
    df_filtered = df_filtered[~hisseli_mask]
    _dq["removed_hisseli"] = n_hisseli
    print(f"Hisseli Tapu kırpıldı: {n_hisseli}")

_dq["removed_net_brut"] = 0
if "Net_m2" in df_filtered.columns and "Brut_m2" in df_filtered.columns:
    _net = pd.to_numeric(df_filtered["Net_m2"], errors="coerce")
    _brut = pd.to_numeric(df_filtered["Brut_m2"], errors="coerce")
    _ratio = _net / _brut
    bad_m2 = ((_net > _brut) | (_ratio < 0.35)).fillna(False)
    n_bad = bad_m2.sum()
    df_filtered = df_filtered[~bad_m2]
    _dq["removed_net_brut"] = n_bad
    print(f"Net_m2 > Brut_m2 veya ratio < 0.35 kırpıldı: {n_bad}")

df_work = df_filtered.copy()
print(f"\nFiltreleme sonrası çalışma seti: {len(df_work)} ilan")
print(f"Fiyat_TL aralığı: {df_work['Fiyat_TL'].min():,.0f} - {df_work['Fiyat_TL'].max():,.0f} TL")
print(f"Net_m2 aralığı: {df_work['Net_m2'].min():,.0f} - {df_work['Net_m2'].max():,.0f} m²")
print(f"Fiyat_m2 aralığı: {df_work['Fiyat_m2'].min():,.0f} - {df_work['Fiyat_m2'].max():,.0f} TL/m²")

# =========================================================
# BÖLÜM 2: ANORMAL İLAN KÜMELENMELERİ
# =========================================================
print("\n" + "=" * 80)
print("BÖLÜM 2: ANORMAL İLAN KÜMELENMELERİ VE REZİDÜEL ANALİZ")
print("=" * 80)

# 2.1 Çok yüksek fiyat/m2 ilanları
print("\n--- 2.1 Çok Yüksek Fiyat/m2 İlanları (Top 1%) ---")
fm2_p99 = df_work["Fiyat_m2"].quantile(0.99)
fm2_p95 = df_work["Fiyat_m2"].quantile(0.95)
fm2_p97 = df_work["Fiyat_m2"].quantile(0.97)
print(f"Fiyat_m2 P95: {fm2_p95:,.0f} TL/m²")
print(f"Fiyat_m2 P97: {fm2_p97:,.0f} TL/m²")
print(f"Fiyat_m2 P99: {fm2_p99:,.0f} TL/m²")

high_fm2 = df_work[df_work["Fiyat_m2"] > fm2_p95]
print(f"P95 üstü ilan sayısı: {len(high_fm2)}")
if "Il" in high_fm2.columns:
    print("Şehir dağılımı (P95 üstü):")
    print(high_fm2["Il"].value_counts().to_string())

if "Ilce" in high_fm2.columns:
    print("\nİlçe dağılımı (P95 üstü, top 15):")
    ilce_counts = high_fm2.groupby(["Il", "Ilce"]).size().sort_values(ascending=False).head(15)
    for (il, ilce), cnt in ilce_counts.items():
        subset = high_fm2[(high_fm2["Il"] == il) & (high_fm2["Ilce"] == ilce)]
        print(f"  {il} / {ilce}: {cnt} ilan, Ort. Fiyat_m2: {subset['Fiyat_m2'].mean():,.0f}, Ort. Fiyat: {subset['Fiyat_TL'].mean():,.0f}")

# 2.2 Çok düşük fiyat/m2 ilanları
print("\n--- 2.2 Çok Düşük Fiyat/m2 İlanları (Bottom 3%) ---")
fm2_p03 = df_work["Fiyat_m2"].quantile(0.03)
fm2_p05 = df_work["Fiyat_m2"].quantile(0.05)
print(f"Fiyat_m2 P3: {fm2_p03:,.0f} TL/m²")
print(f"Fiyat_m2 P5: {fm2_p05:,.0f} TL/m²")

low_fm2 = df_work[df_work["Fiyat_m2"] < fm2_p05]
print(f"P5 altı ilan sayısı: {len(low_fm2)}")
if "Ilce" in low_fm2.columns:
    print("İlçe dağılımı (P5 altı, top 15):")
    ilce_counts = low_fm2.groupby(["Il", "Ilce"]).size().sort_values(ascending=False).head(15)
    for (il, ilce), cnt in ilce_counts.items():
        subset = low_fm2[(low_fm2["Il"] == il) & (low_fm2["Ilce"] == ilce)]
        print(f"  {il} / {ilce}: {cnt} ilan, Ort. Fiyat_m2: {subset['Fiyat_m2'].mean():,.0f}, Ort. Fiyat: {subset['Fiyat_TL'].mean():,.0f}, Ort. m2: {subset['Net_m2'].mean():,.0f}")

# 2.3 Net_m2 çok küçük (< 25m2) ilanlar
print("\n--- 2.3 Çok Küçük m2 İlanları (Net_m2 < 25) ---")
tiny = df_work[df_work["Net_m2"] < 25]
print(f"Net_m2 < 25 ilan sayısı: {len(tiny)}")
if len(tiny) > 0:
    print(f"Fiyat aralığı: {tiny['Fiyat_TL'].min():,.0f} - {tiny['Fiyat_TL'].max():,.0f} TL")
    print(f"Fiyat_m2 aralığı: {tiny['Fiyat_m2'].min():,.0f} - {tiny['Fiyat_m2'].max():,.0f} TL/m²")
    if "Il" in tiny.columns:
        print("Şehir dağılımı:", tiny["Il"].value_counts().to_string())
    if "Tipi" in tiny.columns:
        print("Tipi dağılımı:", tiny["Tipi"].value_counts().head(10).to_string())

# 2.4 Çok büyük m2 (Net_m2 >= 300)
print("\n--- 2.4 Çok Büyük m2 İlanları (Net_m2 >= 300) ---")
big = df_work[df_work["Net_m2"] >= 300]
print(f"Net_m2 >= 300 ilan sayısı: {len(big)}")
if len(big) > 0:
    print(f"Fiyat aralığı: {big['Fiyat_TL'].min():,.0f} - {big['Fiyat_TL'].max():,.0f} TL")
    print(f"Fiyat_m2 aralığı: {big['Fiyat_m2'].min():,.0f} - {big['Fiyat_m2'].max():,.0f} TL/m²")
    for bucket in [(300,400), (400,500), (500,700), (700,1000)]:
        sub = big[(big["Net_m2"] >= bucket[0]) & (big["Net_m2"] < bucket[1])]
        if len(sub) > 0:
            print(f"  {bucket[0]}-{bucket[1]} m²: {len(sub)} ilan, Ort. Fiyat: {sub['Fiyat_TL'].mean():,.0f}, Ort. Fiyat_m2: {sub['Fiyat_m2'].mean():,.0f}")

# 2.5 Tipi dağılımı
print("\n--- 2.5 Tipi Dağılımı ---")
if "Tipi" in df_work.columns:
    tipi_stats = df_work.groupby("Tipi").agg(
        Count=("Fiyat_TL", "count"),
        Ort_Fiyat=("Fiyat_TL", "mean"),
        Med_Fiyat=("Fiyat_TL", "median"),
        Ort_m2=("Net_m2", "mean"),
        Ort_Fiyat_m2=("Fiyat_m2", "mean"),
        Std_Fiyat=("Fiyat_TL", "std")
    ).sort_values("Count", ascending=False)
    print(tipi_stats.to_string())

# 2.6 Tapu Durumu dağılımı
print("\n--- 2.6 Tapu Durumu Dağılımı ---")
if "Tapu Durumu" in df_work.columns:
    tapu_stats = df_work.groupby("Tapu Durumu").agg(
        Count=("Fiyat_TL", "count"),
        Ort_Fiyat=("Fiyat_TL", "mean"),
        Med_Fiyat=("Fiyat_TL", "median"),
        Ort_Fiyat_m2=("Fiyat_m2", "mean"),
    ).sort_values("Count", ascending=False)
    print(tapu_stats.to_string())

# =========================================================
# BÖLÜM 3: BÜYÜK FIYAT TUTARSIZLIKLARI
# =========================================================
print("\n" + "=" * 80)
print("BÖLÜM 3: İLÇE/MAHALLE İÇİ BÜYÜK FİYAT TUTARSIZLIKLARI")
print("=" * 80)

# Her ilçe için fiyat_m2 standart sapması / ortalama oranı (CV)
if "Ilce" in df_work.columns:
    ilce_cv = df_work.groupby(["Il", "Ilce"])["Fiyat_m2"].agg(["mean", "std", "count"])
    ilce_cv["cv"] = ilce_cv["std"] / ilce_cv["mean"]
    ilce_cv = ilce_cv[ilce_cv["count"] >= 10].sort_values("cv", ascending=False)
    
    print("\n--- En yüksek Fiyat/m2 değişkenliği olan ilçeler (CV) ---")
    print("(MAE'yi en çok etkileyen ilçeler - model bu ilçelerde çok hata yapar)")
    print(ilce_cv.head(20).to_string())

# =========================================================
# BÖLÜM 4: ŞÜPHELI İLAN PAT ERNLERİ
# =========================================================
print("\n" + "=" * 80)
print("BÖLÜM 4: ŞÜPHELI ILAN PATERNLERİ")
print("=" * 80)

# 4.1 Fiyat ile m2 arasında mantıksız ilişki
# Çok büyük m2'ye sahip ama çok düşük fiyat
print("\n--- 4.1 Büyük m2, düşük fiyat (potansiyel arsa/ticari) ---")
big_cheap = df_work[(df_work["Net_m2"] >= 200) & (df_work["Fiyat_m2"] < 10000)]
print(f"Net_m2 >= 200 & Fiyat_m2 < 10000: {len(big_cheap)} ilan")
if len(big_cheap) > 0:
    if "Il" in big_cheap.columns:
        print("Şehir dağılımı:", big_cheap["Il"].value_counts().to_string())
    if "Tipi" in big_cheap.columns:
        print("Tipi dağılımı:", big_cheap["Tipi"].value_counts().head(10).to_string())
    print(f"Fiyat aralığı: {big_cheap['Fiyat_TL'].min():,.0f} - {big_cheap['Fiyat_TL'].max():,.0f}")

# 4.2 1+0/1+1 ama çok yüksek fiyat (>= 5M)
if "Oda_sayi" in df_work.columns:
    print("\n--- 4.2 1+0/1+1 ama >= 5M TL ---")
    small_expensive = df_work[(df_work["Oda_sayi"] <= 2) & (df_work["Fiyat_TL"] >= 5_000_000)]
    print(f"Oda <= 2 & Fiyat >= 5M: {len(small_expensive)} ilan")
    if len(small_expensive) > 0:
        print(f"Fiyat aralığı: {small_expensive['Fiyat_TL'].min():,.0f} - {small_expensive['Fiyat_TL'].max():,.0f}")
        print(f"m2 aralığı: {small_expensive['Net_m2'].min():,.0f} - {small_expensive['Net_m2'].max():,.0f}")

# 4.3 Oda/m2 oranı mantıksız
if "Oda_sayi" in df_work.columns:
    print("\n--- 4.3 m2 başına oda sayısı mantıksız ---")
    m2_per_oda = df_work["Net_m2"] / df_work["Oda_sayi"].replace(0, np.nan)
    
    too_low = m2_per_oda < 8  # 8m2'den küçük oda => saçma
    too_high = m2_per_oda > 80  # 80m2 oda başına => büyük villa/saçma
    print(f"m2/oda < 8: {too_low.sum()} ilan")
    print(f"m2/oda > 80: {too_high.sum()} ilan")

# =========================================================
# BÖLÜM 5: BRÜT/NET M2 TUTARSIZLIKLARI
# =========================================================
print("\n" + "=" * 80)
print("BÖLÜM 5: BRÜT/NET M2 TUTARSIZLIKLARI")
print("=" * 80)

if "Net_m2" in df_work.columns and "Brut_m2" in df_work.columns:
    both = df_work.dropna(subset=["Net_m2", "Brut_m2"])
    both = both[(both["Net_m2"] > 0) & (both["Brut_m2"] > 0)]
    ratio = both["Net_m2"] / both["Brut_m2"]
    
    print(f"Her iki m2 de mevcut: {len(both)} ilan")
    print(f"Net/Brüt oranı istatistikleri:")
    print(f"  Min: {ratio.min():.2f}")
    print(f"  P5 : {ratio.quantile(0.05):.2f}")
    print(f"  P25: {ratio.quantile(0.25):.2f}")
    print(f"  Med: {ratio.median():.2f}")
    print(f"  P75: {ratio.quantile(0.75):.2f}")
    print(f"  P95: {ratio.quantile(0.95):.2f}")
    print(f"  Max: {ratio.max():.2f}")
    
    # Net = Brüt olan ilanlar (potansiyel veri kalitesi sorunu)
    equal = (both["Net_m2"] == both["Brut_m2"]).sum()
    print(f"\nNet_m2 == Brut_m2 olan ilan: {equal} ({equal/len(both)*100:.1f}%)")
    
    # Ratio > 1 (Net > Brüt) - zaten filtreleniyor ama check
    wrong_ratio = (ratio > 1).sum()
    print(f"Net > Brüt olan: {wrong_ratio}")

    # Çok düşük ratio (< 0.5) - hala veri setinde olanlar
    very_low = (ratio < 0.5).sum()
    print(f"Net/Brüt < 0.5 olan: {very_low}")

# =========================================================
# BÖLÜM 6: ŞEHİR & İLÇE BAZLI DERİN ANALİZ
# =========================================================
print("\n" + "=" * 80)
print("BÖLÜM 6: ŞEHİR BAZLI DETAYLI ANALİZ")
print("=" * 80)

for city in ["İstanbul", "Ankara", "İzmir"]:
    city_data = df_work[df_work["Il"] == city]
    if len(city_data) == 0:
        continue
    
    print(f"\n{'='*60}")
    print(f"{city} ({len(city_data)} ilan)")
    print(f"{'='*60}")
    
    print(f"Fiyat İstatistikleri:")
    print(f"  Min: {city_data['Fiyat_TL'].min():,.0f} TL")
    print(f"  P5 : {city_data['Fiyat_TL'].quantile(0.05):,.0f} TL")
    print(f"  Med: {city_data['Fiyat_TL'].median():,.0f} TL")
    print(f"  Ort: {city_data['Fiyat_TL'].mean():,.0f} TL")
    print(f"  P95: {city_data['Fiyat_TL'].quantile(0.95):,.0f} TL")
    print(f"  Max: {city_data['Fiyat_TL'].max():,.0f} TL")
    print(f"  Std: {city_data['Fiyat_TL'].std():,.0f} TL")
    print(f"  CV : {city_data['Fiyat_TL'].std() / city_data['Fiyat_TL'].mean():.2f}")
    
    print(f"\nFiyat_m2 İstatistikleri:")
    print(f"  Min: {city_data['Fiyat_m2'].min():,.0f}")
    print(f"  P5 : {city_data['Fiyat_m2'].quantile(0.05):,.0f}")
    print(f"  Med: {city_data['Fiyat_m2'].median():,.0f}")
    print(f"  Ort: {city_data['Fiyat_m2'].mean():,.0f}")
    print(f"  P95: {city_data['Fiyat_m2'].quantile(0.95):,.0f}")
    print(f"  Max: {city_data['Fiyat_m2'].max():,.0f}")
    
    # İlçe bazlı en yüksek CV
    if "Ilce" in city_data.columns:
        ilce_stats = city_data.groupby("Ilce").agg(
            n=("Fiyat_TL", "count"),
            mean_fiyat=("Fiyat_TL", "mean"),
            std_fiyat=("Fiyat_TL", "std"),
            mean_fm2=("Fiyat_m2", "mean"),
            std_fm2=("Fiyat_m2", "std"),
            mean_m2=("Net_m2", "mean"),
        )
        ilce_stats["cv_fiyat"] = ilce_stats["std_fiyat"] / ilce_stats["mean_fiyat"]
        ilce_stats["cv_fm2"] = ilce_stats["std_fm2"] / ilce_stats["mean_fm2"]
        
        # Yüksek fiyat varyansı olan ilçeler
        high_cv = ilce_stats[ilce_stats["n"] >= 20].sort_values("cv_fiyat", ascending=False).head(10)
        print(f"\nEn yüksek fiyat CV'si olan ilçeler:")
        for ilce, row in high_cv.iterrows():
            print(f"  {ilce}: n={row['n']:.0f}, CV={row['cv_fiyat']:.2f}, Ort.Fiyat={row['mean_fiyat']:,.0f}, Ort.Fiyat_m2={row['mean_fm2']:,.0f}")

# =========================================================
# BÖLÜM 7: POTANSİYEL KIRPMA ÖNERİLERİ
# =========================================================
print("\n" + "=" * 80)
print("BÖLÜM 7: POTANSİYEL KIRPMA ÖNERİLERİ")
print("=" * 80)

# 7.1 Fiyat_m2 üst sınır analizi
print("\n--- 7.1 Fiyat_m2 Üst Sınır Senaryoları ---")
for threshold in [150000, 120000, 100000, 80000, 60000]:
    n_removed = (df_work["Fiyat_m2"] > threshold).sum()
    print(f"  Fiyat_m2 > {threshold:,}: {n_removed} ilan kırpılır ({n_removed/len(df_work)*100:.2f}%)")

# 7.2 Fiyat_m2 alt sınır analizi
print("\n--- 7.2 Fiyat_m2 Alt Sınır Senaryoları ---")
for threshold in [6000, 7000, 8000, 9000, 10000]:
    n_removed = (df_work["Fiyat_m2"] < threshold).sum()
    print(f"  Fiyat_m2 < {threshold:,}: {n_removed} ilan kırpılır ({n_removed/len(df_work)*100:.2f}%)")

# 7.3 Net_m2 alt sınır
print("\n--- 7.3 Net_m2 Alt Sınır Senaryoları ---")
for threshold in [15, 20, 25, 30, 35, 40]:
    n_removed = (df_work["Net_m2"] < threshold).sum()
    print(f"  Net_m2 < {threshold}: {n_removed} ilan kırpılır ({n_removed/len(df_work)*100:.2f}%)")

# 7.4 Net_m2 üst sınır (mevcut 1000'den düşürmek?)
print("\n--- 7.4 Net_m2 Üst Sınır Senaryoları ---")
for threshold in [200, 250, 300, 400, 500, 700, 1000]:
    n_removed = (df_work["Net_m2"] > threshold).sum()
    print(f"  Net_m2 > {threshold}: {n_removed} ilan kırpılır ({n_removed/len(df_work)*100:.2f}%)")

# 7.5 Fiyat üst sınır
print("\n--- 7.5 Fiyat_TL Üst Sınır Senaryoları ---")
for threshold in [5_000_000, 10_000_000, 15_000_000, 20_000_000, 30_000_000]:
    n_removed = (df_work["Fiyat_TL"] > threshold).sum()
    print(f"  Fiyat > {threshold/1e6:.0f}M: {n_removed} ilan kırpılır ({n_removed/len(df_work)*100:.2f}%)")

# 7.6 Fiyat alt sınır senaryoları (mevcut 400K'dan yükseltmek?)
print("\n--- 7.6 Fiyat_TL Alt Sınır Senaryoları ---")
for threshold in [400_000, 500_000, 600_000, 700_000, 800_000, 1_000_000]:
    n_removed = (df_work["Fiyat_TL"] < threshold).sum()
    print(f"  Fiyat < {threshold/1e3:.0f}K: {n_removed} ilan kırpılır ({n_removed/len(df_work)*100:.2f}%)")

# =========================================================
# BÖLÜM 8: İLAN İÇERİK VE KALİTE ANALİZİ
# =========================================================
print("\n" + "=" * 80)
print("BÖLÜM 8: İLAN İÇERİK VE KALİTE ANALİZİ")
print("=" * 80)

# 8.1 Eksik veri oranları
print("\n--- 8.1 Kritik sütunlarda eksik veri oranları ---")
for col in ["Fiyat_TL", "Net_m2", "Brut_m2", "Oda_sayi", "Ilce", "Mahalle", "Tipi", "Tapu Durumu"]:
    if col in df_work.columns:
        na_pct = df_work[col].isna().sum() / len(df_work) * 100
        print(f"  {col}: {na_pct:.1f}% eksik ({df_work[col].isna().sum()} ilan)")

# 8.2 Oda Sayısı dağılımı
if "Oda_sayi" in df_work.columns:
    print("\n--- 8.2 Oda Sayısı Dağılımı ---")
    oda_counts = df_work["Oda_sayi"].value_counts().sort_index()
    for oda, cnt in oda_counts.items():
        if cnt >= 10:
            subset = df_work[df_work["Oda_sayi"] == oda]
            print(f"  Oda={oda}: {cnt} ilan, Ort.Fiyat={subset['Fiyat_TL'].mean():,.0f}, CV={subset['Fiyat_TL'].std()/subset['Fiyat_TL'].mean():.2f}")

# =========================================================
# BÖLÜM 9: IQR BAZLI OUTLIER ANALİZİ
# =========================================================
print("\n" + "=" * 80)
print("BÖLÜM 9: IQR BAZLI OUTLIER ANALİZİ")
print("=" * 80)

# Her ilçe için IQR bazlı outlier tespiti
if "Ilce" in df_work.columns:
    outlier_counts = []
    for (il, ilce), group in df_work.groupby(["Il", "Ilce"]):
        if len(group) < 10:
            continue
        q1 = group["Fiyat_m2"].quantile(0.25)
        q3 = group["Fiyat_m2"].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 2.0 * iqr
        upper = q3 + 2.0 * iqr
        outliers = group[(group["Fiyat_m2"] < lower) | (group["Fiyat_m2"] > upper)]
        if len(outliers) > 0:
            outlier_counts.append({
                "Il": il,
                "Ilce": ilce,
                "Total": len(group),
                "Outliers": len(outliers),
                "Pct": len(outliers) / len(group) * 100,
            })
    
    if outlier_counts:
        outlier_df = pd.DataFrame(outlier_counts).sort_values("Outliers", ascending=False)
        print("\nİlçe bazlı IQR outlier sayıları (top 20):")
        for _, row in outlier_df.head(20).iterrows():
            print(f"  {row['Il']} / {row['Ilce']}: {row['Outliers']}/{row['Total']} ({row['Pct']:.1f}%) outlier")
        
        total_outliers = outlier_df["Outliers"].sum()
        print(f"\nToplam IQR outlier: {total_outliers} ilan ({total_outliers/len(df_work)*100:.1f}%)")

# =========================================================
# BÖLÜM 10: POTANSIYEL BUG/HATA ANALİZİ (KOD İNCELEME)
# =========================================================
print("\n" + "=" * 80)
print("BÖLÜM 10: VERİ KALİTESİ SORUNLARI")
print("=" * 80)

# 10.1 Duplicate satır kontrolü
dupes = df_work.duplicated(subset=["Fiyat_TL", "Net_m2", "Il", "Ilce"], keep=False)
n_dupes = dupes.sum()
print(f"\n10.1 Potansiyel duplicate ilanlar (aynı fiyat+m2+il+ilce): {n_dupes} ({n_dupes/len(df_work)*100:.1f}%)")

# 10.2 Fiyatın yuvarlak sayı olup olmadığı (bilgilendirici)
round_prices = ((df_work["Fiyat_TL"] % 100000) == 0).sum()
print(f"10.2 Yuvarlak fiyat (100K katı): {round_prices} ({round_prices/len(df_work)*100:.1f}%)")

# 10.3 Fiyat segmentasyonu
print("\n--- 10.3 Fiyat Segmentasyonu ---")
bins = [0, 1e6, 2e6, 3e6, 5e6, 10e6, 20e6, 50e6, 100e6]
labels = ["<1M", "1-2M", "2-3M", "3-5M", "5-10M", "10-20M", "20-50M", ">50M"]
df_work["fiyat_segment"] = pd.cut(df_work["Fiyat_TL"], bins=bins, labels=labels)
seg_stats = df_work.groupby("fiyat_segment", observed=True).agg(
    Count=("Fiyat_TL", "count"),
    Ort_m2=("Net_m2", "mean"),
    Ort_Fm2=("Fiyat_m2", "mean"),
    CV_Fiyat=("Fiyat_TL", lambda x: x.std()/x.mean() if x.mean() > 0 else 0)
)
print(seg_stats.to_string())

# =========================================================
# BÖLÜM 11: İLÇE BAZLI MAE ETKİ TAHMİNİ
# =========================================================
print("\n" + "=" * 80)
print("BÖLÜM 11: İLÇE BAZLI MAE ETKİ TAHMİNİ")
print("=" * 80)

# Basit bir model ile ilçe bazlı hata tahmini
# Her ilçe için medyan fiyat kullanarak hata tahmini
if "Ilce" in df_work.columns:
    ilce_medians = df_work.groupby(["Il", "Ilce"])["Fiyat_TL"].median()
    df_work["pred_simple"] = df_work.apply(
        lambda row: ilce_medians.get((row["Il"], row.get("Ilce", "")), df_work["Fiyat_TL"].median()),
        axis=1
    )
    df_work["abs_err_simple"] = (df_work["Fiyat_TL"] - df_work["pred_simple"]).abs()
    
    # En yüksek hatalı ilçeler
    ilce_err = df_work.groupby(["Il", "Ilce"]).agg(
        n=("Fiyat_TL", "count"),
        mean_abs_err=("abs_err_simple", "mean"),
        total_err=("abs_err_simple", "sum"),
        cv=("Fiyat_TL", lambda x: x.std()/x.mean() if x.mean() > 0 else 0)
    )
    ilce_err = ilce_err[ilce_err["n"] >= 10]
    ilce_err["err_contribution"] = ilce_err["total_err"] / ilce_err["total_err"].sum() * 100
    ilce_err = ilce_err.sort_values("err_contribution", ascending=False)
    
    print("\nEn yüksek MAE katkısı olan ilçeler (top 25):")
    print("(Bu ilçelerdeki varyans azalırsa MAE düşer)")
    for (il, ilce), row in ilce_err.head(25).iterrows():
        print(f"  {il:10s} / {ilce:20s}: n={row['n']:4.0f}, MAE≈{row['mean_abs_err']:,.0f}, Katkı={row['err_contribution']:.1f}%, CV={row['cv']:.2f}")

print("\n" + "=" * 80)
print("ÇIKTI DOSYALARI ÜRETILIYOR")
print("=" * 80)

# --- 1. data_quality_summary.csv ---
_rows = []
for _cn, _cdf in zip(["Istanbul", "Ankara", "Izmir"], dfs):
    _rows.append((f"Raw {_cn} Rows", len(_cdf)))
_rows.append(("Total Raw Rows", len(df_all)))
_rows.append(("Final Working Set", len(df_work)))
_rows.append(("Removed Price Below 400K", _dq.get("removed_price_400k", 0)))
_rows.append(("Removed Price/m2 Below 6000", _dq.get("removed_fm2_6k", 0)))
_rows.append(("Removed NA/Zero", _dq.get("removed_na", 0)))
_rows.append(("Removed Percentile Outliers", _dq.get("removed_percentile", 0)))
_rows.append(("Removed Net_m2 > 1000", _dq.get("removed_m2_1000", 0)))
_rows.append(("Removed Building Type (Bina)", _dq.get("removed_bina", 0)))
_rows.append(("Removed Shared Deed", _dq.get("removed_hisseli", 0)))
_rows.append(("Removed Net/Gross Inconsistency", _dq.get("removed_net_brut", 0)))
_dupes_n = df_work.duplicated(subset=["Fiyat_TL", "Net_m2", "Il", "Ilce"], keep=False).sum()
_rounded_n = ((df_work["Fiyat_TL"] % 100000) == 0).sum()
_iqr_total = 0
if "Ilce" in df_work.columns:
    for (_il, _ilce), _grp in df_work.groupby(["Il", "Ilce"]):
        if len(_grp) < 10: continue
        _q1 = _grp["Fiyat_m2"].quantile(0.25)
        _q3 = _grp["Fiyat_m2"].quantile(0.75)
        _iqr = _q3 - _q1
        _iqr_total += (((_grp["Fiyat_m2"] < _q1 - 2*_iqr) | (_grp["Fiyat_m2"] > _q3 + 2*_iqr)).sum())
_rows.append(("IQR Outliers", _iqr_total))
_rows.append(("Potential Duplicates", _dupes_n))
_rows.append(("Rounded Price Listings", _rounded_n))
pd.DataFrame(_rows, columns=["Metric", "Value"]).to_csv(DQ_OUT / "data_quality_summary.csv", index=False, encoding="utf-8-sig")
print(f"  [OK] data_quality_summary.csv")

# --- 2. high_risk_districts.csv ---
if "Ilce" in df_work.columns:
    _ilce_med = df_work.groupby(["Il", "Ilce"])["Fiyat_TL"].median()
    _pred_s = df_work.apply(lambda r: _ilce_med.get((r["Il"], r.get("Ilce", "")), df_work["Fiyat_TL"].median()), axis=1)
    _abs_e = (df_work["Fiyat_TL"] - _pred_s).abs()
    _ie = df_work.assign(_abs_err=_abs_e).groupby(["Il", "Ilce"]).agg(
        Listing_Count=("Fiyat_TL", "count"), Estimated_MAE_Impact=("_abs_err", "mean"),
        Total_Error=("_abs_err", "sum"), CV=("Fiyat_TL", lambda x: x.std()/x.mean() if x.mean()>0 else 0)
    )
    _ie = _ie[_ie["Listing_Count"] >= 10]
    _ie["Contribution_Percent"] = _ie["Total_Error"] / _ie["Total_Error"].sum() * 100
    _ie = _ie.sort_values("Contribution_Percent", ascending=False).head(30)
    _ie = _ie.reset_index()[["Il", "Ilce", "Listing_Count", "Estimated_MAE_Impact", "Contribution_Percent", "CV"]]
    _ie.columns = ["City", "District", "Listing_Count", "Estimated_MAE_Impact", "Contribution_Percent", "CV"]
    _ie.to_csv(DQ_OUT / "high_risk_districts.csv", index=False, encoding="utf-8-sig")
    print(f"  [OK] high_risk_districts.csv")

# --- 3. outlier_summary_by_district.csv ---
try:
    if outlier_counts:
        _odf = pd.DataFrame(outlier_counts).sort_values("Outliers", ascending=False)
        _odf.columns = ["City", "District", "Total_Count", "Outlier_Count", "Outlier_Rate"]
        _odf.to_csv(DQ_OUT / "outlier_summary_by_district.csv", index=False, encoding="utf-8-sig")
        print(f"  [OK] outlier_summary_by_district.csv")
except NameError:
    pass

# --- 4. suspicious_listing_patterns.csv ---
_patterns = []
_bc = df_work[(df_work["Net_m2"] >= 200) & (df_work["Fiyat_m2"] < 10000)]
_patterns.append(("Large m2 low price", len(_bc), "Potential land/commercial/misclassified listings"))
if "Oda_sayi" in df_work.columns:
    _se = df_work[(df_work["Oda_sayi"] <= 2) & (df_work["Fiyat_TL"] >= 5_000_000)]
    _patterns.append(("Small room high price", len(_se), "Potential luxury studio/residence or noisy listing"))
    _mpo = df_work["Net_m2"] / df_work["Oda_sayi"].replace(0, np.nan)
    _patterns.append(("Unrealistic m2/room (<8)", int((_mpo < 8).sum()), "Possible wrong room or m2 value"))
    _patterns.append(("Unrealistic m2/room (>80)", int((_mpo > 80).sum()), "Possible wrong room or m2 value"))
if "Net_m2" in df_work.columns and "Brut_m2" in df_work.columns:
    _b = df_work.dropna(subset=["Net_m2", "Brut_m2"])
    _b = _b[(_b["Net_m2"] > 0) & (_b["Brut_m2"] > 0)]
    _r = _b["Net_m2"] / _b["Brut_m2"]
    _patterns.append(("Net/Gross ratio below 0.5", int((_r < 0.5).sum()), "Potential area inconsistency"))
_patterns.append(("Potential duplicate listings", _dupes_n, "Same price + m2 + city + district; not automatically removed without URL-level verification"))
_patterns.append(("Rounded price listings", _rounded_n, "Common in real estate listings; informative, not automatically removed"))
pd.DataFrame(_patterns, columns=["Pattern", "Count", "Explanation"]).to_csv(
    DQ_OUT / "suspicious_listing_patterns.csv", index=False, encoding="utf-8-sig")
print(f"  [OK] suspicious_listing_patterns.csv")

# --- 5. data_quality_notes.md ---
_md = """# Data Quality Analysis Notes

This file summarizes the purpose of `data_quality_mae_analysis.py`.

The script does **not** train or evaluate the final model. Instead, it analyzes raw city-level CSV files before training to detect possible data quality problems that may increase MAE.

## Main Findings

- The raw dataset contains **{raw:,}** listings across 3 cities.
- After quality filters, **{work:,}** listings remain for this exploratory analysis.
- High price/m² listings are mostly concentrated in Istanbul and Izmir.
- Luxury and heterogeneous districts such as Beykoz, Sarıyer, Bakırköy, Çeşme and Urla are expected to contribute more to MAE.
- Potential duplicate listings ({dupes:,}) and rounded prices ({rounded:,}) are detected but not automatically removed without URL-level verification.
- IQR-based outlier analysis found {iqr:,} outlier listings across districts.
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
""".format(raw=len(df_all), work=len(df_work), dupes=_dupes_n, rounded=_rounded_n, iqr=_iqr_total)
with open(DQ_OUT / "data_quality_notes.md", "w", encoding="utf-8") as f:
    f.write(_md)
print(f"  [OK] data_quality_notes.md")

print("\n" + "=" * 80)
print("ANALİZ TAMAMLANDI")
print(f"Tüm çıktılar: {DQ_OUT}")
print("=" * 80)

# Tee writer'ı kapat
_sys.stdout = _original_stdout
_report_fh.close()
print(f"[OK] Rapor kaydedildi: {DQ_OUT / 'data_quality_report.txt'}")
