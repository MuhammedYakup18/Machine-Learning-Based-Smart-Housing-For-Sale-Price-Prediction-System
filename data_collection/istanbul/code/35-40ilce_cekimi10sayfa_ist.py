import os
import time
import pandas as pd

from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, WebDriverException

from webdriver_manager.chrome import ChromeDriverManager


# ================== AYARLAR ==================
WAIT_SECONDS = 6

SLEEP_AFTER_LIST_OPEN = 0.6
SLEEP_AFTER_SCROLL = 0.4
SLEEP_BETWEEN_LISTINGS = 0.25

CLICK_SLEEP = 0.15
MAX_EXPAND_ROUNDS = 3

# >>> Her ilçe için 6 sayfa
PAGES_PER_DISTRICT = 6

# >>> PART8: index 35-40 (son ilçe grubu)
# Not: İstanbul 39 ilçe olduğu için bu aralık genelde 4 ilçe döner (index 35-38).
OUTPUT_CSV = "istanbul_part8_35_40.csv"

# "driver.get" takılmalarını 120 sn yerine daha erken yakala
PAGELOAD_TIMEOUT_SEC = 40
SCRIPT_TIMEOUT_SEC = 40

# ChromeDriver path'i bir kere indirip sabitle (restartlerde tekrar indirmesin)
CHROMEDRIVER_PATH = ChromeDriverManager().install()


# İlçe slugları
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

# >>> 35-40 ARALIĞI (index 35-39) | pratikte 35-38 gelir
NEXT5 = list(DISTRICT_SLUG_CANDIDATES.items())[35:40]
DISTRICTS_TO_RUN = dict(NEXT5)


def district_url(slug: str, page: int = 1) -> str:
    base = f"https://www.emlakjet.com/satilik-konut/istanbul-{slug}/"
    if page and page > 1:
        return f"{base}?sayfa={page}"
    return base


def get_driver():
    options = webdriver.ChromeOptions()
    options.add_argument("--start-maximized")
    # options.add_argument("--headless=new")  # istersen aç

    prefs = {"profile.managed_default_content_settings.images": 2}
    options.add_experimental_option("prefs", prefs)

    options.page_load_strategy = "eager"

    driver = webdriver.Chrome(
        service=Service(CHROMEDRIVER_PATH),
        options=options
    )

    driver.set_page_load_timeout(PAGELOAD_TIMEOUT_SEC)
    driver.set_script_timeout(SCRIPT_TIMEOUT_SEC)
    return driver


def is_driver_cmd_timeout(e: Exception) -> bool:
    msg = str(e)
    return ("HTTPConnectionPool(host='localhost'" in msg and "Read timed out" in msg) or \
           ("localhost" in msg and "timed out" in msg)


def safe_get(driver, url: str, retries: int = 3) -> bool:
    """
    driver.get() için: dene -> window.stop -> refresh -> (gerekirse) driver restart
    Dönerken True/False verir (scripti öldürmez).
    """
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


def append_row_to_csv(row: dict, csv_path: str):
    df = pd.DataFrame([row])
    file_exists = os.path.exists(csv_path)
    df.to_csv(
        csv_path,
        mode="a",
        header=not file_exists,
        index=False,
        encoding="utf-8-sig"
    )


def load_existing_urls(csv_path: str) -> set:
    if not os.path.exists(csv_path):
        return set()
    try:
        df = pd.read_csv(csv_path, usecols=["url"])
        return set(df["url"].dropna().astype(str).tolist())
    except Exception:
        return set()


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
    except Exception:
        pass

    try:
        wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, "a[href*='/ilan/']")))
    except Exception:
        return []

    anchors = driver.find_elements(By.CSS_SELECTOR, "a[href*='/ilan/']")
    links = []
    for a in anchors:
        href = a.get_attribute("href")
        if href and "/ilan/" in href:
            links.append(href.split("?")[0])

    return list(dict.fromkeys(links))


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


def parse_listing(driver, url: str) -> dict:
    data = {"url": url}

    data["Baslik"] = None
    data["Fiyat"] = None
    data["Lokasyon"] = None
    for col in LABEL_MAP.values():
        data[col] = None

    data["ParseStatus"] = "OK"
    data["Error"] = None

    ok = safe_get(driver, url, retries=3)
    if not ok:
        data["ParseStatus"] = "SKIP_DRIVER_LOCK"
        data["Error"] = "driver cmd timeout / no response"
        return data

    wait = WebDriverWait(driver, WAIT_SECONDS)

    try:
        title_el = wait.until(EC.presence_of_element_located((By.TAG_NAME, "h1")))
        data["Baslik"] = title_el.text.strip()
    except Exception:
        pass

    try:
        expand_all_daha_fazla_gor_fast(driver)
    except Exception:
        pass

    try:
        body_text = driver.find_element(By.TAG_NAME, "body").text
        lines = [l.strip() for l in body_text.splitlines() if l.strip()]

        price = None
        loc = None
        price_idx = None

        for i, line in enumerate(lines):
            if "TL" in line and "/m²" not in line and "Aidat" not in line and "Depozito" not in line:
                price = line
                price_idx = i
                break

        if price_idx is not None:
            for line in lines[price_idx + 1: price_idx + 10]:
                if " - " in line:
                    loc = line
                    break

        data["Fiyat"] = price
        data["Lokasyon"] = loc
    except Exception:
        pass

    try:
        heading = driver.find_element(
            By.XPATH, "//*[self::h2 or self::h3][contains(., 'İlan Bilgileri')]"
        )
        try:
            info_container = heading.find_element(By.XPATH, "./following::ul[1]")
        except Exception:
            info_container = heading.find_element(By.XPATH, "./following-sibling::*[1]")

        info_data = parse_info_block(info_container, LABEL_MAP)
        data.update(info_data)
    except Exception:
        pass

    return data


def main():
    driver = get_driver()
    processed_urls = load_existing_urls(OUTPUT_CSV)

    try:
        for district_name, slug_list in DISTRICTS_TO_RUN.items():
            print(f"\n[INFO] İlçe: {district_name}")

            picked_slug = None

            for slug in slug_list:
                page1_url = district_url(slug, page=1)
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
                append_row_to_csv(
                    {"Ilce": district_name, "Slug": None, "url": None,
                     "ParseStatus": "NO_LIST", "Error": "liste linki yok"},
                    OUTPUT_CSV
                )
                continue

            all_links = []
            seen = set()

            for page_no in range(1, PAGES_PER_DISTRICT + 1):
                page_url = district_url(picked_slug, page=page_no)
                page_links = get_listing_links_on_page(driver, page_url)

                if page_links is None:
                    print(f"[WARN] {district_name} sayfa {page_no}: driver kilitlendi -> restart")
                    driver = restart_driver(driver)
                    page_links = get_listing_links_on_page(driver, page_url) or []

                if not page_links:
                    print(f"[INFO] {district_name} -> sayfa {page_no}: link yok / açılamadı (devam)")
                    continue

                new_links = [l for l in page_links if l not in seen]
                for l in new_links:
                    seen.add(l)
                    all_links.append(l)

                print(f"[INFO] {district_name} -> slug={picked_slug} | sayfa {page_no} yeni: {len(new_links)} | toplam: {len(all_links)}")

            if not all_links:
                print(f"[WARN] {district_name}: 1-6 sayfada hiç link yok.")
                append_row_to_csv(
                    {"Ilce": district_name, "Slug": picked_slug, "url": None,
                     "ParseStatus": "NO_LINKS_1_6", "Error": "sayfa 1-6 link yok"},
                    OUTPUT_CSV
                )
                continue

            for i, link in enumerate(all_links, start=1):
                if link in processed_urls:
                    continue

                print(f"  [INFO]   ({i}/{len(all_links)}) ilan: {link}")

                try:
                    data = parse_listing(driver, link)

                    if data.get("ParseStatus") == "SKIP_DRIVER_LOCK":
                        driver = restart_driver(driver)

                except Exception as e:
                    data = {"url": link, "ParseStatus": "PARSE_CRASH", "Error": str(e)}
                    data["Baslik"] = None
                    data["Fiyat"] = None
                    data["Lokasyon"] = None
                    for col in LABEL_MAP.values():
                        data[col] = None

                    if is_driver_cmd_timeout(e):
                        driver = restart_driver(driver)

                data["Ilce"] = district_name
                data["Slug"] = picked_slug

                append_row_to_csv(data, OUTPUT_CSV)
                processed_urls.add(link)

                time.sleep(SLEEP_BETWEEN_LISTINGS)

    finally:
        try:
            driver.quit()
        except Exception:
            pass
        print("[INFO] Browser kapatıldı.")


if __name__ == "__main__":
    main()
