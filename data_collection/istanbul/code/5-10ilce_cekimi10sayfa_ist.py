import os
import re
import time
import json
import random
import csv
import pandas as pd

from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException

from webdriver_manager.chrome import ChromeDriverManager


# ================== TEST / RUN AYARLARI ==================
TEST_MODE = False
TEST_DISTRICT_NAME = "Sarıyer"
TEST_DISTRICT_SLUGS = ["sariyer"]

PAGES_PER_DISTRICT = 10  # Her ilçeden 10 sayfa
OUTPUT_CSV = r"C:\Users\MYK\capstone_project\ilan_cekimi\istanbul2\csv\istanbul_part2.csv"
CITY_SLUG = "istanbul"


# ================== İLÇE SLUGLARI (İSTANBUL) ==================
DISTRICT_SLUG_CANDIDATES = {
    "Adalar": ["adalar"],
    "Arnavutköy": ["arnavutkoy"],
    "Ataşehir": ["atasehir"],
    "Avcılar": ["avcilar"],
    "Bağcılar": ["bagcilar"],
    "Bahçelievler": ["bahcelievler"],
    "Bakırköy": ["bakirkoy"],
    "Başakşehir": ["basaksehir"],
    "Bayrampaşa": ["bayrampasa"],
    "Beşiktaş": ["besiktas"],
    "Beykoz": ["beykoz"],
    "Beylikdüzü": ["beylikduzu"],
    "Beyoğlu": ["beyoglu"],
    "Büyükçekmece": ["buyukcekmece"],
    "Çatalca": ["catalca"],
    "Çekmeköy": ["cekmekoy"],
    "Esenler": ["esenler"],
    "Esenyurt": ["esenyurt"],
    "Eyüpsultan": ["eyupsultan", "eyup"],
    "Fatih": ["fatih"],
    "Gaziosmanpaşa": ["gaziosmanpasa"],
    "Güngören": ["gungoren"],
    "Kadıköy": ["kadikoy"],
    "Kağıthane": ["kagithane"],
    "Kartal": ["kartal"],
    "Küçükçekmece": ["kucukcekmece"],
    "Maltepe": ["maltepe"],
    "Pendik": ["pendik"],
    "Sancaktepe": ["sancaktepe"],
    "Sarıyer": ["sariyer"],
    "Silivri": ["silivri"],
    "Sultanbeyli": ["sultanbeyli"],
    "Sultangazi": ["sultangazi"],
    "Şile": ["sile"],
    "Şişli": ["sisli"],
    "Tuzla": ["tuzla"],
    "Ümraniye": ["umraniye"],
    "Üsküdar": ["uskudar"],
    "Zeytinburnu": ["zeytinburnu"],
}

# 6–10 ilçeler: index 5..9 (0-based) => Bahçelievler, Bakırköy, Başakşehir, Bayrampaşa, Beşiktaş
DISTRICT_RANGE_START = 5
DISTRICT_RANGE_END = 10


# ================== GENEL AYARLAR ==================
WAIT_SECONDS = 8
SLEEP_AFTER_LIST_OPEN = 0.45
SLEEP_AFTER_SCROLL = 0.35
SLEEP_BETWEEN_LISTINGS = 0.15
CLICK_SLEEP = 0.15
MAX_EXPAND_ROUNDS = 2

PAGELOAD_TIMEOUT_SEC = 40
SCRIPT_TIMEOUT_SEC = 40

CHROMEDRIVER_PATH = ChromeDriverManager().install()


# ================== İLAN BİLGİLERİ SÜTUNLARI (istanbul_merged_all.csv ile uyumlu) ==================
LABEL_MAP = {
    "İlan Numarası": "İlan Numarası",
    "İlan Oluşturma Tarihi": "İlan Oluşturma Tarihi",
    "İlan Güncelleme Tarihi": "İlan Güncelleme Tarihi",
    "Türü": "Türü",
    "Kategorisi": "Kategorisi",
    "Tipi": "Tipi",
    "Net Metrekare": "Net Metrekare",
    "Brüt Metrekare": "Brüt Metrekare",
    "Oda Sayısı": "Oda Sayısı",
    "Binanın Yaşı": "Binanın Yaşı",
    "Bulunduğu Kat": "Bulunduğu Kat",
    "Binanın Kat Sayısı": "Binanın Kat Sayısı",
    "Isıtma Tipi": "Isıtma Tipi",
    "Kullanım Durumu": "Kullanım Durumu",
    "Krediye Uygunluk": "Krediye Uygunluk",
    "Tapu Durumu": "Tapu Durumu",
    "Site İçerisinde": "Site İçerisinde",
    "Takas": "Takas",
    "Banyo Sayısı": "Banyo Sayısı",
    "Fiyat Durumu": "Fiyat Durumu",
}

DEMO_KEYS = [
    "Toplam Nüfus",
    "Eğitim Durumu",
    "Ortalama Yaş",
    "Medeni Hal",
    "Sosyo-Ekonomik Statü",
    "Hane Halkı Geliri",
]

BASE_COLUMNS = [
    "İlan Oluşturma Tarihi",
    "Net Metrekare",
    "Ilce",
    "Error",
    "Fiyat Durumu",
    "Kategorisi",
    "Binanın Yaşı",
    "Tipi",
    "Tapu Durumu",
    "Türü",
    "Slug",
    "Takas",
    "url",
    "Banyo Sayısı",
    "__source_file",
    "İlan Numarası",
    "Isıtma Tipi",
    "Baslik",
    "Kullanım Durumu",
    "Binanın Kat Sayısı",
    "Fiyat",
    "İlan Güncelleme Tarihi",
    "Oda Sayısı",
    "Site İçerisinde",
    "Bulunduğu Kat",
    "ParseStatus",
    "Lokasyon",
    "Krediye Uygunluk",
    "Brüt Metrekare",
]

EXTRA_COLUMNS = [
    "Il", "Ilce_sayfa", "Mahalle",

    "Yakin_Ulasim_Min_m",
    "Yakin_Egitim_Min_m",
    "Yakin_Market_Min_m",
    "Yakininda_JSON",

    "Ilan_Ozellikleri",
    "Ilan_Ozellik_Sayisi",

    "Bolge_Ortalama_Kiralik_TL",
    "Bolge_Ortalama_Satilik_TL",
    "Bolge_Ortalama_Geri_Donus_Suresi_Yil",

    "Bolge_1Y_Deger_Degisimi",

    "Demo_Toplam_Nufus",
    "Demo_Egitim_Durumu",
    "Demo_Ortalama_Yas",
    "Demo_Medeni_Hal",
    "Demo_Sosyo_Ekonomik_Statu",
    "Demo_Hane_Halki_Geliri",
    "Demo_Hane_Halki_Geliri_TL",
]

OUTPUT_COLUMNS = BASE_COLUMNS + EXTRA_COLUMNS


# ================== HELPERS ==================
LISTING_URL_RE = re.compile(r"^https?://(www\.)?emlakjet\.com/ilan/.+-\d+$", re.IGNORECASE)
DIST_RE = re.compile(r"^\s*(\d+(?:[.,]\d+)?)\s*(km|m)\s*$", re.I)

NEARBY_BAD_TOKENS = [
    "ücretsiz", "ilan ver", "önerilen ilanlar", "anasayfa>", "satılık", "kiralık",
    "net metrekare", "brüt metrekare", "ilan açıklaması", "ilan bilgileri",
    "kat", "m²", "m2"
]

_SCHEMA_OK_CACHE = set()

def ensure_csv_schema(csv_path: str, columns: list) -> str:
    """
    CSV şemasını %100 garanti eder:
    - Dosya yoksa oluşturur (doğru header ile).
    - Dosya varsa ama header farklıysa: _OLD_... diye yedekler, doğru header ile yeni dosya açar.
    - Dosya kilitliyse (Excel açık vs): _NEW_... diye yeni dosyaya geçer.
    """
    out_dir = os.path.dirname(csv_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    if csv_path in _SCHEMA_OK_CACHE and os.path.exists(csv_path):
        return csv_path

    if not os.path.exists(csv_path):
        pd.DataFrame(columns=columns).to_csv(
            csv_path, index=False, encoding="utf-8-sig",
            quoting=csv.QUOTE_ALL, lineterminator="\n"
        )
        _SCHEMA_OK_CACHE.add(csv_path)
        return csv_path

    try:
        with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
            header = next(csv.reader(f), [])
    except Exception:
        header = []

    if header == columns:
        _SCHEMA_OK_CACHE.add(csv_path)
        return csv_path

    ts = int(time.time())
    bak = csv_path.replace(".csv", f"_OLD_{ts}.csv")

    try:
        os.replace(csv_path, bak)
        print(f"[WARN] CSV şeması farklıydı. Eski dosya yedeklendi: {bak}")

        pd.DataFrame(columns=columns).to_csv(
            csv_path, index=False, encoding="utf-8-sig",
            quoting=csv.QUOTE_ALL, lineterminator="\n"
        )
        _SCHEMA_OK_CACHE.add(csv_path)
        return csv_path

    except PermissionError:
        new_csv = csv_path.replace(".csv", f"_NEW_{ts}.csv")
        print(f"[WARN] CSV kilitli (Excel açık olabilir). Yeni dosyaya geçiyorum: {new_csv}")

        pd.DataFrame(columns=columns).to_csv(
            new_csv, index=False, encoding="utf-8-sig",
            quoting=csv.QUOTE_ALL, lineterminator="\n"
        )
        _SCHEMA_OK_CACHE.add(new_csv)
        return new_csv


def district_url(city_slug: str, district_slug: str, page: int = 1) -> str:
    base = f"https://www.emlakjet.com/satilik-konut/{city_slug}-{district_slug}/"
    if page and page > 1:
        return f"{base}?sayfa={page}"
    return base

def normalize_url(u: str) -> str:
    if not u:
        return u
    return u.split("?")[0].split("#")[0]

def get_driver():
    options = webdriver.ChromeOptions()
    options.add_argument("--start-maximized")
    # options.add_argument("--headless=new")  # istersen aç

    options.add_argument("--disable-gpu")
    options.add_argument("--disable-extensions")
    options.add_argument("--disable-notifications")
    options.add_argument("--blink-settings=imagesEnabled=false")

    prefs = {"profile.managed_default_content_settings.images": 2}
    options.add_experimental_option("prefs", prefs)
    options.page_load_strategy = "eager"

    driver = webdriver.Chrome(service=Service(CHROMEDRIVER_PATH), options=options)
    driver.set_page_load_timeout(PAGELOAD_TIMEOUT_SEC)
    driver.set_script_timeout(SCRIPT_TIMEOUT_SEC)
    return driver

def is_driver_cmd_timeout(e: Exception) -> bool:
    msg = str(e)
    return ("HTTPConnectionPool(host='localhost'" in msg and "Read timed out" in msg) or \
           ("localhost" in msg and "timed out" in msg)

def safe_get(driver, url: str, retries: int = 3) -> bool:
    for _ in range(retries):
        try:
            driver.get(url)
            return True
        except TimeoutException:
            try:
                driver.execute_script("window.stop();")
            except Exception:
                pass
            return True
        except Exception as e:
            if is_driver_cmd_timeout(e):
                return False
            try:
                driver.execute_script("window.stop();")
            except Exception:
                pass
            try:
                driver.refresh()
                return True
            except Exception:
                pass
    return False

def restart_driver(driver):
    try:
        driver.quit()
    except Exception:
        pass
    return get_driver()

def load_existing_urls(csv_path: str) -> set:
    if not os.path.exists(csv_path):
        return set()
    try:
        df = pd.read_csv(csv_path, usecols=["url"], encoding="utf-8-sig")
        return set(df["url"].dropna().astype(str).tolist())
    except Exception:
        return set()

def append_row_to_csv(row: dict, csv_path: str, columns: list) -> str:
    csv_path = ensure_csv_schema(csv_path, columns)

    fixed = {c: row.get(c, None) for c in columns}
    df = pd.DataFrame([fixed], columns=columns)

    df.to_csv(
        csv_path,
        mode="a",
        header=False,          # header garanti
        index=False,
        encoding="utf-8-sig",
        quoting=csv.QUOTE_ALL,
        lineterminator="\n",
    )
    return csv_path

def scroll_to_element(driver, el):
    try:
        driver.execute_script("arguments[0].scrollIntoView({block:'center'});", el)
        time.sleep(0.35)
    except Exception:
        pass

def expand_all_daha_fazla_gor_fast(driver):
    clicked = set()
    for _ in range(MAX_EXPAND_ROUNDS):
        try:
            buttons = driver.find_elements(
                By.XPATH,
                "//*[contains(normalize-space(), 'Daha Fazla Gör') or contains(normalize-space(), 'Daha Fazla Göster')]"
            )
        except Exception:
            buttons = []

        did_click = False
        for btn in buttons:
            try:
                if not btn.is_displayed():
                    continue
                key = btn.get_attribute("outerHTML")
                if not key or key in clicked:
                    continue
                driver.execute_script("arguments[0].click();", btn)
                clicked.add(key)
                did_click = True
                time.sleep(CLICK_SLEEP)
            except Exception:
                pass

        if not did_click:
            break

def get_listing_links_on_page(driver, page_url: str):
    ok = safe_get(driver, page_url, retries=3)
    if not ok:
        return None

    wait = WebDriverWait(driver, WAIT_SECONDS)
    time.sleep(SLEEP_AFTER_LIST_OPEN)

    try:
        driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(SLEEP_AFTER_SCROLL)
        driver.execute_script("window.scrollTo(0, 0);")
        time.sleep(0.2)
    except Exception:
        pass

    try:
        wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, "a[href*='/ilan/']")))
    except Exception:
        return []

    anchors = driver.find_elements(By.CSS_SELECTOR, "a[href*='/ilan/']")
    links = []
    for a in anchors:
        href = normalize_url(a.get_attribute("href"))
        if href and LISTING_URL_RE.match(href):
            links.append(href)

    return list(dict.fromkeys(links))

def money_to_int(text: str):
    if not text:
        return None
    m = re.search(r"([\d\.\,]+)", str(text))
    if not m:
        return None
    s = m.group(1).replace(".", "").replace(",", "")
    try:
        return int(s)
    except Exception:
        return None

def parse_distance_to_meters(text: str):
    if not text:
        return None
    t = str(text).strip().lower()
    if "m²" in t or "m2" in t:
        return None
    m = DIST_RE.match(t.replace("\u00a0", " "))
    if not m:
        return None
    val = float(m.group(1).replace(",", "."))
    unit = m.group(2).lower()
    return int(val * 1000) if unit == "km" else int(val)

def find_heading(driver, contains_text: str):
    xp = f"//*[self::h2 or self::h3][contains(normalize-space(.), '{contains_text}')]"
    els = driver.find_elements(By.XPATH, xp)
    return els[0] if els else None

def find_section_root_by_heading_and_tabs(driver, heading_text: str, tab_texts: list, max_up: int = 10):
    heading = None
    try:
        heading = driver.find_element(By.XPATH, f"//*[contains(normalize-space(.), '{heading_text}')]")
    except Exception:
        heading = find_heading(driver, heading_text)

    if not heading:
        return None

    cur = heading
    for _ in range(max_up):
        try:
            parent = cur.find_element(By.XPATH, "..")
        except Exception:
            break

        hits = 0
        for t in tab_texts:
            try:
                if parent.find_elements(By.XPATH, f".//*[normalize-space(.)='{t}']"):
                    hits += 1
            except Exception:
                pass
        if hits >= 2:
            return parent
        cur = parent

    return heading

def click_tab_in_root(driver, root, tab_text: str):
    try:
        tabs = root.find_elements(
            By.XPATH,
            f".//*[self::button or self::a or self::div][normalize-space(.)='{tab_text}']"
        )
        for tab in tabs:
            if tab.is_displayed():
                driver.execute_script("arguments[0].click();", tab)
                time.sleep(0.35)
                return True
        return False
    except Exception:
        return False

def wait_nearby_list_loaded(driver, root):
    def _cond(_):
        try:
            els = root.find_elements(
                By.XPATH,
                ".//*[contains(normalize-space(.), ' m') or contains(normalize-space(.), 'km')]"
            )
            for e in els:
                if not e.is_displayed():
                    continue
                txt = (e.text or "").strip()
                if parse_distance_to_meters(txt) is not None:
                    return True
        except Exception:
            return False
        return False

    try:
        WebDriverWait(driver, 5).until(_cond)
    except Exception:
        pass

def extract_pois_from_root(root, limit: int = 8):
    pois = []
    seen = set()

    try:
        candidates = root.find_elements(
            By.XPATH,
            ".//*[contains(normalize-space(.), ' m') or contains(normalize-space(.), 'km')]"
        )
    except Exception:
        candidates = []

    for el in candidates:
        try:
            if not el.is_displayed():
                continue
        except Exception:
            continue

        txt = (el.text or "").strip()
        dist_m = parse_distance_to_meters(txt)
        if dist_m is None:
            continue

        row = None
        for xp in ["./ancestor::li[1]", "./ancestor::div[1]"]:
            try:
                row = el.find_element(By.XPATH, xp)
                if row is not None:
                    break
            except Exception:
                continue
        if row is None:
            continue

        try:
            if not row.is_displayed():
                continue
        except Exception:
            continue

        lines = [l.strip() for l in (row.text or "").splitlines() if l.strip()]
        if not lines:
            continue

        name = None
        for l in lines:
            if parse_distance_to_meters(l) is not None:
                continue
            low = l.lower()
            if any(bad in low for bad in NEARBY_BAD_TOKENS):
                continue
            if ">" in l:
                continue
            if len(l) < 3 or len(l) > 80:
                continue
            name = l
            break

        if not name:
            continue

        key = (name, dist_m)
        if key in seen:
            continue

        seen.add(key)
        pois.append({"name": name, "distance_m": dist_m})

        if len(pois) >= limit:
            break

    return pois


# ================== PARSE: Temel Başlık/Fiyat + Lokasyon ==================
def extract_basic_header(driver):
    out = {"Baslik": None, "Fiyat": None}
    try:
        h1 = WebDriverWait(driver, WAIT_SECONDS).until(EC.presence_of_element_located((By.TAG_NAME, "h1")))
        out["Baslik"] = h1.text.strip()
    except Exception:
        pass

    try:
        body = driver.find_element(By.TAG_NAME, "body").text
        lines = [l.strip() for l in body.splitlines() if l.strip()]
        for l in lines:
            if "TL" in l and "/m²" not in l and "Aidat" not in l and "Depozito" not in l:
                out["Fiyat"] = l
                break
    except Exception:
        pass

    return out

def extract_location(driver):
    out = {"Lokasyon": None, "Il": None, "Ilce_sayfa": None, "Mahalle": None}
    try:
        body = driver.find_element(By.TAG_NAME, "body").text
        lines = [l.strip() for l in body.splitlines() if l.strip()]
        for l in lines:
            if re.match(r"^(İstanbul|Ankara|İzmir)\s*-\s*[^-]+-\s*.+", l):
                out["Lokasyon"] = l
                parts = [p.strip() for p in l.split("-")]
                if len(parts) >= 3:
                    out["Il"] = parts[0]
                    out["Ilce_sayfa"] = parts[1]
                    out["Mahalle"] = "-".join(parts[2:]).strip()
                break
    except Exception:
        pass
    return out


# ================== PARSE: İlan Bilgileri ==================
def parse_info_block(info_container, label_map):
    lines = [l.strip() for l in info_container.text.splitlines() if l.strip()]
    result = {col_name: None for col_name in label_map.values()}

    for i, line in enumerate(lines):
        for label, col_name in label_map.items():
            if result[col_name] is not None:
                continue

            if line == label and i + 1 < len(lines):
                value = lines[i + 1].strip()
                if value:
                    result[col_name] = value
                continue

            if line.startswith(label + " "):
                value = line[len(label):].strip(" :\u00a0")
                if value:
                    result[col_name] = value

    return result

def extract_ilan_bilgileri_columns(driver):
    out = {c: None for c in LABEL_MAP.values()}
    try:
        heading = driver.find_element(By.XPATH, "//*[self::h2 or self::h3][contains(., 'İlan Bilgileri')]")
        scroll_to_element(driver, heading)

        try:
            info_container = heading.find_element(By.XPATH, "./following::ul[1]")
        except Exception:
            info_container = heading.find_element(By.XPATH, "./following-sibling::*[1]")

        parsed = parse_info_block(info_container, LABEL_MAP)
        out.update(parsed)
    except Exception:
        pass
    return out


# ================== PARSE: İlan Özellikleri ==================
def extract_listing_features(driver):
    out = {"Ilan_Ozellikleri": None, "Ilan_Ozellik_Sayisi": None}
    heading = find_heading(driver, "İlan Özellikleri")
    if not heading:
        return out

    scroll_to_element(driver, heading)

    try:
        block = heading.find_element(By.XPATH, "./ancestor::*[contains(., 'İlan Özellikleri')][1]")
    except Exception:
        return out

    tab_names = ["İç Özellikler", "Dış Özellikler", "Konum Özellikleri"]
    items = []

    def collect(block_el):
        try:
            lis = block_el.find_elements(By.XPATH, ".//li")
        except Exception:
            lis = []
        for li in lis:
            t = (li.text or "").strip()
            if not t:
                continue
            if "TL" in t or "m²" in t or "m2" in t or len(t) > 80:
                continue
            if t not in items:
                items.append(t)

    collect(block)

    for tab in tab_names:
        try:
            tab_el = block.find_element(By.XPATH, f".//*[normalize-space(.)='{tab}']")
            driver.execute_script("arguments[0].click();", tab_el)
            time.sleep(0.35)
            collect(block)
        except Exception:
            pass

    if items:
        out["Ilan_Ozellikleri"] = "|".join(items)
        out["Ilan_Ozellik_Sayisi"] = len(items)

    return out


# ================== PARSE: Yakınında Neler Var? ==================
def extract_nearby_with_distances(driver):
    out = {
        "Yakin_Ulasim_Min_m": None,
        "Yakin_Egitim_Min_m": None,
        "Yakin_Market_Min_m": None,
        "Yakininda_JSON": None
    }

    root = find_section_root_by_heading_and_tabs(
        driver,
        heading_text="Yakınında Neler Var",
        tab_texts=["Ulaşım", "Eğitim Kurumları", "Marketler"]
    )
    if not root:
        return out

    scroll_to_element(driver, root)

    tabs = [
        ("Ulaşım", "Yakin_Ulasim_Min_m"),
        ("Eğitim Kurumları", "Yakin_Egitim_Min_m"),
        ("Marketler", "Yakin_Market_Min_m"),
    ]

    all_data = {}

    for tab_text, min_col in tabs:
        if not click_tab_in_root(driver, root, tab_text):
            continue

        wait_nearby_list_loaded(driver, root)
        pois = extract_pois_from_root(root, limit=8)
        if not pois:
            continue

        all_data[tab_text] = pois
        out[min_col] = min(p["distance_m"] for p in pois if p.get("distance_m") is not None)

        time.sleep(0.10 + random.random() * 0.10)

    if all_data:
        out["Yakininda_JSON"] = json.dumps(all_data, ensure_ascii=False, separators=(",", ":"))

    return out


# ================== PARSE: Bölge Raporu + Demografik ==================
def extract_region_report_and_demo(driver):
    out = {
        "Bolge_Ortalama_Kiralik_TL": None,
        "Bolge_Ortalama_Satilik_TL": None,
        "Bolge_Ortalama_Geri_Donus_Suresi_Yil": None,

        "Bolge_1Y_Deger_Degisimi": None,
        "Demo_Toplam_Nufus": None,
        "Demo_Egitim_Durumu": None,
        "Demo_Ortalama_Yas": None,
        "Demo_Medeni_Hal": None,
        "Demo_Sosyo_Ekonomik_Statu": None,
        "Demo_Hane_Halki_Geliri": None,
        "Demo_Hane_Halki_Geliri_TL": None,
    }

    root = find_section_root_by_heading_and_tabs(
        driver,
        heading_text="Bölge Raporu",
        tab_texts=["Fiyat Endeksi", "Demografik Bilgiler"]
    )
    if not root:
        return out

    scroll_to_element(driver, root)

    click_tab_in_root(driver, root, "Fiyat Endeksi")
    time.sleep(0.35)

    try:
        lines = [l.strip() for l in (root.text or "").splitlines() if l.strip()]
    except Exception:
        lines = []

    def next_line_value(key: str):
        for i, l in enumerate(lines):
            if l == key and i + 1 < len(lines):
                return lines[i + 1]
        return None

    rent_txt = next_line_value("Ortalama Kiralık Fiyatı")
    if rent_txt:
        out["Bolge_Ortalama_Kiralik_TL"] = money_to_int(rent_txt)

    sale_txt = next_line_value("Ortalama Satılık Fiyatı")
    if sale_txt:
        out["Bolge_Ortalama_Satilik_TL"] = money_to_int(sale_txt)

    back_txt = next_line_value("Ortalama Geri Dönüş Süresi")
    if back_txt:
        m = re.search(r"(\d+)", back_txt)
        if m:
            try:
                out["Bolge_Ortalama_Geri_Donus_Suresi_Yil"] = int(m.group(1))
            except Exception:
                pass

    chg_txt = next_line_value("1 Yıllık Değer Değişimi")
    if chg_txt:
        m = re.search(r"(-?\d+)", chg_txt.replace("%", ""))
        if m:
            try:
                out["Bolge_1Y_Deger_Degisimi"] = int(m.group(1))
            except Exception:
                pass

    clicked_demo = click_tab_in_root(driver, root, "Demografik Bilgiler")
    if not clicked_demo:
        return out

    try:
        WebDriverWait(driver, 6).until(lambda d: "Toplam Nüfus" in (root.text or ""))
    except Exception:
        pass

    demo_text = root.text or ""
    demo_lines = [l.strip() for l in demo_text.splitlines() if l.strip()]

    demo_map = {}
    for k in DEMO_KEYS:
        for i, l in enumerate(demo_lines):
            if l == k and i + 1 < len(demo_lines):
                demo_map[k] = demo_lines[i + 1]
                break

    out["Demo_Toplam_Nufus"] = demo_map.get("Toplam Nüfus")
    out["Demo_Egitim_Durumu"] = demo_map.get("Eğitim Durumu")
    out["Demo_Ortalama_Yas"] = demo_map.get("Ortalama Yaş")
    out["Demo_Medeni_Hal"] = demo_map.get("Medeni Hal")
    out["Demo_Sosyo_Ekonomik_Statu"] = demo_map.get("Sosyo-Ekonomik Statü")
    out["Demo_Hane_Halki_Geliri"] = demo_map.get("Hane Halkı Geliri")
    out["Demo_Hane_Halki_Geliri_TL"] = money_to_int(out["Demo_Hane_Halki_Geliri"])

    return out


# ================== PARSE LISTING ==================
def init_row(url: str):
    row = {c: None for c in OUTPUT_COLUMNS}
    row["url"] = url
    row["ParseStatus"] = "OK"
    row["Error"] = None
    row["__source_file"] = None
    return row

def parse_listing(driver, url: str) -> dict:
    row = init_row(url)

    ok = safe_get(driver, url, retries=3)
    if not ok:
        row["ParseStatus"] = "SKIP_DRIVER_LOCK"
        row["Error"] = "driver cmd timeout / no response"
        return row

    try:
        expand_all_daha_fazla_gor_fast(driver)
    except Exception:
        pass

    row.update(extract_basic_header(driver))
    row.update(extract_location(driver))
    row.update(extract_ilan_bilgileri_columns(driver))
    row.update(extract_nearby_with_distances(driver))
    row.update(extract_listing_features(driver))
    row.update(extract_region_report_and_demo(driver))

    return row


# ================== MAIN ==================
def main():
    global OUTPUT_CSV

    # Şema/kolon kontrol (başta net gör)
    print("[DEBUG] CSV PATH:", os.path.abspath(OUTPUT_CSV))
    print("[DEBUG] OUTPUT_COLUMNS len:", len(OUTPUT_COLUMNS), "| Yakininda_JSON:", ("Yakininda_JSON" in OUTPUT_COLUMNS))

    if "Yakininda_JSON" not in OUTPUT_COLUMNS:
        raise RuntimeError("OUTPUT_COLUMNS yanlış görünüyor. (Yakininda_JSON yok)")

    # CSV şemasını %100 garanti et (gerekirse _OLD/_NEW oluşturur)
    OUTPUT_CSV = ensure_csv_schema(OUTPUT_CSV, OUTPUT_COLUMNS)
    print("[DEBUG] ACTIVE CSV:", OUTPUT_CSV)

    driver = get_driver()
    processed_urls = load_existing_urls(OUTPUT_CSV)

    # İlçeleri seç
    if TEST_MODE:
        districts_to_run = {TEST_DISTRICT_NAME: TEST_DISTRICT_SLUGS}
    else:
        items = list(DISTRICT_SLUG_CANDIDATES.items())
        districts_to_run = dict(items[DISTRICT_RANGE_START:DISTRICT_RANGE_END])

    try:
        for district_name, slug_list in districts_to_run.items():
            print(f"\n[INFO] İlçe: {district_name}")

            picked_slug = None
            for slug in slug_list:
                page1_url = district_url(CITY_SLUG, slug, page=1)
                links = get_listing_links_on_page(driver, page1_url)

                if links is None:
                    print("[WARN] driver kilitlendi -> restart")
                    driver = restart_driver(driver)
                    links = get_listing_links_on_page(driver, page1_url)

                if links:
                    picked_slug = slug
                    break

            if not picked_slug:
                print(f"[WARN] {district_name}: ilan linki alınamadı.")
                err_row = init_row(url=None)
                err_row["Ilce"] = district_name
                err_row["Slug"] = None
                err_row["ParseStatus"] = "NO_LIST"
                err_row["Error"] = "liste linki yok"
                OUTPUT_CSV = append_row_to_csv(err_row, OUTPUT_CSV, OUTPUT_COLUMNS)
                continue

            all_links = []
            seen = set()

            for page_no in range(1, PAGES_PER_DISTRICT + 1):
                page_url = district_url(CITY_SLUG, picked_slug, page=page_no)
                page_links = get_listing_links_on_page(driver, page_url)

                if page_links is None:
                    print(f"[WARN] {district_name} sayfa {page_no}: driver kilitlendi -> restart")
                    driver = restart_driver(driver)
                    page_links = get_listing_links_on_page(driver, page_url) or []

                if not page_links:
                    print(f"[INFO] {district_name} -> sayfa {page_no}: link yok")
                    continue

                new_links = [l for l in page_links if l not in seen]
                for l in new_links:
                    seen.add(l)
                    all_links.append(l)

                print(f"[INFO] {district_name} -> sayfa {page_no} yeni: {len(new_links)} | toplam: {len(all_links)}")
                time.sleep(0.1 + random.random() * 0.2)

            for i, link in enumerate(all_links, start=1):
                if link in processed_urls:
                    continue

                print(f"  [INFO] ({i}/{len(all_links)}) ilan: {link}")

                try:
                    data = parse_listing(driver, link)
                    if data.get("ParseStatus") == "SKIP_DRIVER_LOCK":
                        driver = restart_driver(driver)
                except Exception as e:
                    data = init_row(url=link)
                    data["ParseStatus"] = "PARSE_CRASH"
                    data["Error"] = str(e)
                    if is_driver_cmd_timeout(e):
                        driver = restart_driver(driver)

                data["Ilce"] = district_name
                data["Slug"] = picked_slug

                OUTPUT_CSV = append_row_to_csv(data, OUTPUT_CSV, OUTPUT_COLUMNS)
                processed_urls.add(link)

                time.sleep(SLEEP_BETWEEN_LISTINGS)

    finally:
        try:
            driver.quit()
        except Exception:
            pass
        print("[INFO] Browser kapatıldı.")
        print("[INFO] Final CSV:", OUTPUT_CSV)


if __name__ == "__main__":
    main()

