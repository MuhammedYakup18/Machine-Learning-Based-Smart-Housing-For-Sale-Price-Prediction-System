# merge_city_csvs.py
# Sehir bazli CSV parcalarini birlestirip proje kokune tek dosya olarak yazar.
# Kullanim: python data_collection/merge_city_csvs.py

from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(__file__).resolve().parent

CITIES = {
    "istanbul": DATA_DIR / "istanbul" / "csv",
    "ankara":   DATA_DIR / "ankara"   / "csv",
    "izmir":    DATA_DIR / "izmir"    / "csv",
}


def read_csv_robust(fp: Path) -> pd.DataFrame:
    """Farkli encoding ve ayiricilari deneyerek CSV okur."""
    encodings = ["utf-8-sig", "utf-8", "cp1254", "latin1"]
    for enc in encodings:
        try:
            df = pd.read_csv(fp, encoding=enc, sep=None, engine="python")
            if df.shape[1] > 1:
                return df
        except Exception:
            pass
    for enc in encodings:
        for sep in [",", ";", "\t", "|"]:
            try:
                df = pd.read_csv(fp, encoding=enc, sep=sep)
                if df.shape[1] > 1:
                    return df
            except Exception:
                pass
    raise RuntimeError(f"CSV okunamadi: {fp}")


def merge_city(city_name: str, csv_dir: Path) -> int:
    """Bir sehir icin CSV parcalarini birlestirip proje kokune yazar."""
    out_file = PROJECT_ROOT / f"{city_name}_merged_all.csv"
    csv_files = sorted(csv_dir.glob(f"{city_name}*.csv"))
    csv_files = [f for f in csv_files if f.name != out_file.name]

    if not csv_files:
        print(f"  [UYARI] {csv_dir} icinde '{city_name}*.csv' bulunamadi, atlaniyor.")
        return 0

    dfs = []
    for fp in csv_files:
        df = read_csv_robust(fp)
        df["__source_file"] = fp.name
        dfs.append(df)

    merged = pd.concat(dfs, ignore_index=True, sort=False)

    # URL varsa tekrarlilari sil
    if "url" in merged.columns:
        merged["url"] = merged["url"].astype(str).str.strip()
        merged = merged.drop_duplicates(subset=["url"], keep="first")

    merged.to_csv(out_file, index=False, encoding="utf-8-sig")
    print(f"  [OK] {city_name}: {len(csv_files)} dosya -> {len(merged)} satir -> {out_file.name}")
    return len(merged)


def main():
    print("=" * 60)
    print("  CSV BIRLESTIRME (merge_city_csvs.py)")
    print("=" * 60)
    total = 0
    for city, csv_dir in CITIES.items():
        total += merge_city(city, csv_dir)
    print(f"\n  Toplam: {total} satir")
    print("=" * 60)


if __name__ == "__main__":
    main()
