# ===============================
# data_cleaning_rec.py
# ===============================
#
# Cleaning for the property RECOMMENDER (content-based filtering).
#
#   python -m src.recommender.data_cleaning_rec
#
# 1. Shared cleaning: src/data/data_cleaning.basic_cleaning(training=True)
#    -> exactly the same rows and values as the price model's cleaning
#       (same dropped rows, same fixes), written once and reused here.
# 2. Recommender-only steps (this file):
#    - rename lattitude -> latitude
#    - nearby transportation hubs as one clean text column
#    - price_range bins (used as a filter in the UI)
#    - drop columns the recommender does not use
#    - merge the web-scraped project text (rent/buy ranges, reviews,
#      tech specs / USPs) and build the amenities / nearby / features text
#
# Inputs : data/raw/f_original magicbricks cleaned 12022 data.csv
#          data/raw/magic_text_webscrapping.csv
# Output : data/cleaned/final_cleaned_rec_data.csv
#
# The Copilot (MCP) files from the old project are NOT built here; they get
# their own stage in the Copilot phase.
# ===============================

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.data.data_cleaning import basic_cleaning, load_data

# =====================================================
# LOGGER SETUP
# =====================================================
logger = logging.getLogger("property_data_cleaning_rec")
logger.setLevel(logging.INFO)

handler = logging.StreamHandler()
handler.setLevel(logging.INFO)
handler.setFormatter(logging.Formatter(fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s"))

if not logger.handlers:
    logger.addHandler(handler)


# =====================================================
# TRANSPORTATION HUBS
# =====================================================
TRANSPORT_HUB_COLS = [
    "transportation hub_1", "transportation hub_2", "transportation hub_3",
    "transportation hub_4", "transportation hub_5",
]


def split_combined_stations(item):
    """'A and B railway stations' -> ['A railway station', 'B railway station']."""
    match = re.search(r"(.+?) and (.+?) (railway|monorail) stations?", item)
    if match:
        part1 = match.group(1).strip()
        part2 = match.group(2).strip()
        station_type = match.group(3).strip()
        return [f"{part1} {station_type} station", f"{part2} {station_type} station"]
    return [item]


def clean_transportation_hubs(text):
    """First pass: normalise names, remove unwanted entries, split combined stations, dedup. NaN if nothing is left."""
    if pd.isna(text):
        return text

    # Replace entire problematic pattern BEFORE splitting
    text = text.replace(
        "chembur monorail station(46.4 km), tilak nagar railway station (harbour line)(45.7 km), bolinj naka bus stop(1.8 km)",
        "virar railway station"
    )

    items = [i.strip().lower() for i in text.split(",")]

    unwanted_keywords = [
        "sector 14", "shilp chowk", "ganesh chowk",
        "shree saibaba mandir", "mansarovar railway station",
        "mangatram petrol pump bus stop", "jangal mangal road",
        "(central and western lines)", "(western and harbour line)",
        "(central and western line)", "(western line)",
        "(harbour line)", "(central line)", "navda phata", "gavhan phata",
        "mint colony", "bolinj naka bus", "vakola bridge", "kolivery village bus stop",
        "various stations on the chembur-sant gadge maharaj monorail network",
        "trends - seawoods grand central mall", "sector - 40",
        "koparkhairane railway station", "hanuman road bus stop",
        "kasarvadavali naka", "eastern freeway", "new golden nest bus stop",
        "traction substation dahisar western railway", "(east)", "eastern freeway",
        "(central and harbour lines)", "(vasai-diva-panvel memu line)",
        "vvmc headquater bus stop", "(central and trans-harbour lines)"
    ]

    cleaned = []
    for item in items:
        item = item.replace("nearest-", "") \
            .replace("upcoming-", "") \
            .replace("upcoming", "") \
            .replace("upcoming metro station kasardavali", "upcoming kasarvadavali metro station") \
            .replace("bhayander", "bhayandar") \
            .replace("rd", "road") \
            .replace("rasayani train station", "rasayani railway station") \
            .replace("thane railway station east bus stop", "thane railway station") \
            .replace("nr.panvel railway station.", "panvel railway station") \
            .strip()

        # remove only if exact words
        if item.strip().lower() in ["mumbai", "railway station"]:
            continue

        if any(kw in item for kw in unwanted_keywords):
            continue

        if "panvel railway junction" in item:
            item = item.replace("panvel railway junction", "panvel railway station")

        cleaned.extend(split_combined_stations(item))

    # remove duplicates while preserving order
    final = list(dict.fromkeys(cleaned))

    if not final:
        return np.nan
    return ", ".join(final)


# Known messy multi-station strings -> one main station (rs = railway station,
# ms = metro station, mono = monorail)
TRANSPORT_REPLACEMENTS = [
    ("malad railway station(3.1 km), kandivali railway station(1.8 km)", "kandivali rs"),
    ("malad railway station(10.0 km), kandivali railway station(10.1 km), mulund railway station(1.4 km), panch rasta(0.0 km)", "mulund rs"),
    ("ram mandir railway station(8.5 km), borivali railway station(0.7 km), borivali railway station(0.0 km)", "borivali rs"),
    ("pethpada metro station(1.9 km), raghunath metro station(2.9 km), kharghar railway station(2.3 km)", "kharghar rs"),
    ("dahisar railway station(9.8 km), borivali railway station(7.6 km)", "borivali rs"),
    ("panvel railway station(0.4 km), panvel railway station", "panvel rs"),
    ("teen hath naka(1.9 km), thane railway station(1.9 km), shivaji chowk / kalwa naka(1.9 km), bramand metro station(3.7 km)", "thane rs"),
    ("lower parel railway station(1.6 km), currey road station(1.9 km)", "lower parel rs"),
    ("kandivali railway station(10.3 km), nahur railway station(1.7 km)", "nahur rs"),
    ("ghatkopar railway station(0.8 km), kanjurmarg railway station(5.9 km)", "ghatkopar rs"),
    ("bandra worli sea link(4.8 km), lower parel monorail station(1.6 km), sant gadge maharaj monorail station(1.1 km), mahalakshmi railway station(0.7 km)", "mahalakshmi rs"),
    ("bandra railway station, khar road railway station, bandra railway station(1.6 km)", "bandra rs"),
    ("prabhadevi railway station(2.6 km), bandra worli sea link(5.1 km)", "prabhadevi rs"),
    ("taloja panchnand railway station(3.2 km), taloja metro station(3.8 km), taloja panchnand railway station(3.3 km)", "taloja panchnand rs"),
    ("bamandongri railway station, kharkopar railway station(4.4 km)", "kharkopar rs"),
    ("ghatkopar metro station(5.7 km), vidyavihar railway station(4.5 km), ghatkopar railway station(5.8 km)", "ghatkopar rs"),
    ("seawoods darawe railway station(1.0 km), seawoods metro station(1.0 km)", "seawoods darawe rs"),
    ("andheri railway station(10.3 km), versova metro station(13.2 km)", "andheri rs"),
    ("andheri railway station(2.9 km), versova metro station(0.9 km)", "andheri rs"),
    ("ghatkopar metro station(9.3 km), vidyavihar railway station(9.1 km)", "vidyavihar rs"),
    ("parel village bus stop(0.2 km), cotton green railway station(0.2 km)", "cotton green rs"),
    ("mahim junction railway station(0.5 km), bandra worli sea link(3.0 km), mahim railway station(0.5 km)", "mahim rs"),
    ("kanjurmarg railway station(39.3 km), virar railway station(0.1 km), sakinaka metro station(40.8 km)", "virar rs"),
    ("thane railway station(3.0 km), kasarvadavali metro station(7.1 km)", "thane rs"),
    ("bhayandar railway station(4.8 km), mira road railway station(7.8 km)", "bhayandar rs"),
    ("bandra worli sea link(8.0 km), bandra railway station(4.9 km), khar road railway station(3.3 km)", "khar road rs"),
    ("virar railway station(7.3 km), vasai road railway station(1.4 km)", "vasai road rs"),
    ("mira road railway station(13.2 km), bhayandar railway station(9.8 km)", "bhayandar rs"),
    ("grant road railway stations(0.7 km), mumbai central railway station(0.6 km)", "mumbai central rs"),
    ("kasarvadavali metro station(8.3 km), thane railway station(1.4 km)", "thane rs"),
    ("mira road railway station(0.4 km), dahisar railway station(3.2 km)", "mira road rs"),
    ("dockyaroad road railway station(38.1 km), bhayandar railway station(1.0 km)", "bhayandar rs"),
    ("naigaon monorail station, dadar east monorail station, dadar railway station(0.4 km)", "dadar rs"),
    ("sanpada railway station(1.2 km), juinagar railway station(0.3 km), sanpada railway station(1.1 km)", "juinagar rs"),
    ("belapur metro station(0.2 km), belapur railway station (e)(0.3 km), sector 7 metro station(1.2 km), kharghar sector 7 rbi colony metro station(1.1 km)", "belapur rs"),
    ("bhandup railway station, nahur railway station", "bhandup rs"),
    ("jogeshwari(1.1 km), and ram mandir railway stations(2.3 km)", "jogeshwari rs"),
    ("khar road railway station(4.4 km), bandra railway station(6.1 km), bandra worli sea link(9.3 km)", "khar road rs"),
    ("bandra railway station(2.2 km), bandra worli sea link(4.5 km)", "bandra rs"),
    ("kandivali railway station, malad railway station", "malad rs"),
    ("bhayandar railway station(4.6 km), mira road railway station(2.5 km)", "mira road rs"),
    ("cbd belapur metro terminal(4.2 km), vashi railway station(2.4 km)", "vashi rs"),
    ("asalpha metro station(2.4 km), mumbai(2.3 km)", "asalpha ms"),
    ("wadala monorail station(20.8 km), gtb nagar monorail station(19.1 km)", "wadala mono"),
    ("wadala bridge monorail station(0.5 km)", "wadala mono"),
    ("wadala bridge(5.2 km)", "wadala mono"),
    ("metro station kasaroadavali(0.7 km), kharbav railway station(4.0 km)", "kharbav rs"),
    ("bandra worli sea link(2.8 km), mahim junction railway station(0.7 km)", "mahim rs"),
    ("charni road railway station(2.1 km), mumbai central railway station(2.7 km)", "charni road rs"),
    ("kandivali railway station(12.6 km), mulund check naka depo(1.2 km), malad railway station(12.3 km)", "malad rs"),
    ("dombivali railway station(1.2 km), dombivali metro station(1.2 km)", "dombivali rs"),
    ("andheri and azad nagar metro stations(0.8 km), andheri railway station(1.0 km)", "andheri rs"),
    ("virar railway station(1.3 km), railway station(0.7 km)", "virar rs"),
    ("asangaon railway station(27.8 km), shahad railway station(2.0 km), ulhasnagar railway station(1.3 km), vithalwadi railway station(1.6 km)", "ulhasnagar rs"),
    ("khandeshwar metro station(2.8 km), panvel railway station(0.8 km)", "panvel rs"),
    ("mumbai cst mumbai central(12.7 km)", "mumbai central rs"),
    ("dombivali metro station(2.6 km), dombivali railway station(2.6 km)", "dombivali rs"),
    ("jogeshwari(2.9 km), and ram mandir railway stations(2.4 km)", "jogeshwari rs"),
    ("mahavir nagar metro station(3.3 km), borivali railway station(1.1 km)", "borivali rs"),
    ("khar road railway station(4.4 km), bandra railway station(6.0 km)", "khar road rs"),
    ("bhayandar railway station(4.6 km), mira road railway station(2.5 km)", "mira road rs"),
    ("lower parel(9.7 km)", "lower parel rs"),
    ("sant gadge maharaj chowk monorail station(7.6 km)", "mahalakshmi rs"),
    ("mith chowky bus stop(0.0 km)", "malad rs"),
    ("balkum naka(0.0 km)", "thane rs"),
    ("bandra worli sealink(6.5 km)", "mahim rs"),
    ("dahisar check naka(0.2 km)", "dahisar rs"),
]


def clean_transportation(text):
    """Second pass: short names (rs / ms / mono), no distances, ' / ' separated."""
    if not isinstance(text, str) or text.strip() == "":
        return ""

    text = text.lower().strip()

    # replace entire problematic pattern BEFORE splitting (applied in this order)
    for old, new in TRANSPORT_REPLACEMENTS:
        text = text.replace(old, new)

    # remove (x km)
    text = re.sub(r"\(\d+(\.\d+)?\s*km\)", "", text)

    parts = [p.strip() for p in text.split(",") if p.strip()]

    cleaned = []
    for item in parts:
        if "railway station" in item:
            item = f"{item.replace('railway station', '').strip()} rs"
        elif "metro station" in item:
            item = f"{item.replace('metro station', '').strip()} ms"
        elif "monorail station" in item:
            item = f"{item.replace('monorail station', '').strip()} mono"
        elif "monorail" in item:
            item = f"{item.replace('monorail', '').strip()} mono"
        cleaned.append(item)

    # remove duplicates while preserving order, then join with " / "
    return " / ".join(dict.fromkeys(cleaned))


def add_transportation_hubs(df: pd.DataFrame) -> pd.DataFrame:
    """Combine the 5 'transportation hub_N' columns into one clean 'transportation_hubs' column."""
    df = df.copy()
    df["transportation_hubs"] = df[TRANSPORT_HUB_COLS].apply(
        lambda row: ", ".join(str(v) for v in row if pd.notna(v) and str(v) != "nan"),
        axis=1
    )
    df = df.drop(columns=TRANSPORT_HUB_COLS)

    df["transportation_hubs"] = df["transportation_hubs"].apply(clean_transportation_hubs)
    df["transportation_hubs"] = df["transportation_hubs"].replace("", np.nan)
    df["transportation_hubs"] = df["transportation_hubs"].apply(clean_transportation)
    df["transportation_hubs"] = df["transportation_hubs"].replace("", np.nan)
    return df


# =====================================================
# PRICE RANGE (filter in the UI)
# =====================================================
def add_price_range(df: pd.DataFrame, bin_size: float = 0.50) -> pd.DataFrame:
    """Bin price (Cr) into 0.50 Cr ranges, e.g. '1.00 - 1.50'."""
    df = df.copy()
    bins = np.arange(0, df['price'].max() + bin_size, bin_size)
    labels = [f"{bins[i]:.2f} - {bins[i+1]:.2f}" for i in range(len(bins) - 1)]
    df['price_range'] = pd.cut(df['price'], bins=bins, labels=labels, include_lowest=True, right=True)
    return df


# Columns from the shared cleaning that the recommender does not use
REC_DROP_COLUMNS = [
    'numberofrooms', 'bb_beds', 'leftbb_beds', 'bb_bed', 'leftbb_bed', 'multi_bed_filled', 'bb_baths', 'leftbb_baths', 'bb_bath', 'leftbb_bath', 'multi_bath_filled',
    'bb_covered-parking', 'leftbb_covered-parking', 'many_car parking', 'leftmany_car parking', 'md_price breakup', 'property_loc', 'many_transaction type',
    'leftmany_transaction type', 'many_type of ownership', 'leftmany_type of ownership', 'many_status', 'leftmany_status', 'many_lifts', 'md_lift', 'leftmany_lifts',
    'many_lift', 'leftmany_lift', 'multi_lift_filled', 'aboutpjt_total floors', 'many_floor', 'leftmany_floor', 'md_floors allowed for construction',
    'many_age of construction', 'leftmany_age of construction', 'bb_balcony', 'leftbb_balcony', 'bb_balconies', 'leftbb_balconies',
    'leftmany_additional rooms', 'many_additional rooms', 'md_additional rooms', 'leftmany_facing', 'many_facing', 'ap_unit', 'ap_tower',
    'ap_tower & unit', 'geo', 'potentialaction', 'md_overlooking', 'aboutpjt_project size',
    'educational institute_1', 'educational institute_2', 'educational institute_3', 'educational institute_4', 'educational institute_5',
    'shopping centre_1', 'shopping centre_2', 'shopping centre_3', 'shopping centre_4', 'shopping centre_5',
    'commercial hub_1', 'commercial hub_2', 'commercial hub_3', 'commercial hub_4', 'commercial hub_5',
    'hospital_1', 'hospital_2', 'hospital_3', 'hospital_4', 'hospital_5',
    'tourist spot_1', 'tourist spot_2', 'tourist spot_3', 'tourist spot_4',
    'url', 'image', 'name', 'wholeaddress', 'address',
    'water_availability_hours', 'available_units', 'towers', 'locality_review_count',
    'bath_bed_ratio', 'bed_area_ratio', 'bed_bath_ratio', 'bed_balcony_ratio',
    'project_density', 'compactness_ratio', 'floor_ratio', 'remaining_floors',
    'area_per_bedroom', 'area_per_bathroom', 'area_per_balcony', 'area_per_parking',
    'balcony_to_bed_ratio', 'parking_to_bed_ratio', 'lift_to_total_floor_ratio',
    'overall_min_mean_km', 'overall_avg_mean_km', 'overall_min_min_km', 'overall_avg_min_km',
    'seller', 'tourist_mean_km', 'tourist_min_km', 'hospital_mean_km', 'hospital_min_km', 'transport_mean_km', 'transport_min_km',
]


# =====================================================
# WEB-SCRAPED TEXT FEATURES
# =====================================================
def extract_range(value):
    """
    First two numbers in the text as (low, high).
    means 'between ₹ 37- ₹ 60 / sqft' -> (37, 60), '₹ 13,400- ₹ 22,400 / sqft' -> (13400, 22400);
    one number -> (n, n); nothing -> (None, None).
    """
    if pd.isna(value):
        return None, None
    nums = re.findall(r'\d+', str(value).replace(',', ''))
    if len(nums) >= 2:
        return int(nums[0]), int(nums[1])
    elif len(nums) == 1:
        return int(nums[0]), int(nums[0])
    return None, None


def clean_text(text):
    """
    Text for TF-IDF.
    means lowercase, 'min' / 'mins' -> 'minutes', '5km' -> '5 km', every non-letter/digit -> space, single spaces; "" for NaN.
    """
    if pd.isna(text):
        return ""
    text = str(text).replace('\xa0', ' ').replace('|', ' ').lower()
    text = re.sub(r'\bmins?\b', 'minutes', text)
    text = re.sub(r'(\d)(km)', r'\1 km', text)
    text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()


def clean_review(text):
    """
    Review text cleanup (keeps punctuation).
    means lowercase, adds a space after '.' when a letter follows ('good.nice' -> 'good. nice'), single spaces; "" for NaN.
    """
    if pd.isna(text):
        return ""
    text = str(text).replace('\xa0', ' ')
    text = re.sub(r'\.(?=[a-zA-Z])', '. ', text)
    text = text.lower()
    return re.sub(r'\s+', ' ', text).strip()


OVERALL_REMOVE_PHRASES = [
    "residents feel that", "people liked", "however", "there are some concerns",
    "some concerns", "buyers experienced", "while there is",
]


def clean_overall(text):
    """
    Overall review cleanup.
    means lowercase, removes filler phrases (OVERALL_REMOVE_PHRASES), every non-letter/digit -> space, single spaces; "" for NaN.
    """
    if pd.isna(text):
        return ""
    text = str(text).lower()
    for phrase in OVERALL_REMOVE_PHRASES:
        text = text.replace(phrase, "")
    text = text.replace('\xa0', ' ')
    text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()


# marketing words that carry no information
FLUFF_WORDS = [
    "luxurious", "luxury", "grand", "magnificent",
    "premium", "world class", "royal", "elite",
    "beautiful", "stunning", "amazing",
    "timeless appeal", "modern lifestyle",
    "exclusive", "high end", "ultra modern",
    "spacious living", "elegant lifestyle",
    "beautifully designed", "lavish", "iconic",
    "state of the art", "best in class"
]


def remove_fluff(text):
    """Remove marketing words (FLUFF_WORDS) from the text; also inside longer words ('grand' in 'grandeur')."""
    if not text:
        return ""
    text = str(text).lower()
    for word in FLUFF_WORDS:
        text = text.replace(word, "")
    return text


def apply_tfidf_filter(series, max_df=0.85, min_df=2, max_features=5000):
    """
    Keep only words in the TF-IDF vocabulary.
    means drops words in > 85% of rows (max_df), in < 2 rows (min_df), English stop words and 1-letter words,
    and keeps at most the 5000 most frequent words (max_features).
    """
    vectorizer = TfidfVectorizer(max_df=max_df, min_df=min_df, max_features=max_features, stop_words='english')
    vectorizer.fit(series.fillna(''))
    vocab = set(vectorizer.get_feature_names_out())
    return series.apply(lambda text: " ".join(w for w in str(text).split() if w in vocab))


def clean_transport(text):
    """Expand short names back to words (rs -> railway station, ...)."""
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r'\brs\b', 'railway station', text)
    text = re.sub(r'\bms\b', 'metro station', text)
    text = re.sub(r'\bmo\b', 'monorail', text)
    text = re.sub(r'\bmono\b', 'monorail', text)
    return re.sub(r'\s+', ' ', text).strip()


def parse_places(text):
    """'a(1.2 km), b' -> [('a', 1.2), ('b', None)]"""
    if pd.isna(text) or str(text).strip() == "":
        return []
    result = []
    for p in str(text).split(','):
        p = p.strip().lower().replace("nearest-", "").replace("nr.", "")
        match = re.match(r'(.*)\(([\d\.]+)\s*km\)', p)
        if match:
            result.append((match.group(1).strip(), float(match.group(2))))
        else:
            result.append((p, None))
    return result


def location_to_text(lst, prefix=""):
    """
    Places -> one text, duplicates removed.
    means For transport, only stations, tagged by distance: <= 2 km or unknown = nearby, <= 5 = close,
    <= 10 = accessible, more = far, and the text starts with "transport".
    eg: [('thane railway station', 1.2), ('viviana mall', 3.0)] with prefix "transport" -> 'transport nearby thane railway station'.
    """
    if not lst:
        return ""

    texts = []
    seen = set()
    for name, dist in lst:
        if not name:
            continue

        name = name.strip().lower().replace("upcoming-", "upcoming ")
        name = re.sub(r'[^\w\s]', ' ', name)
        name = re.sub(r'\s+', ' ', name).strip()

        if prefix == "transport" and not any(k in name for k in ["station", "metro", "railway", "junction", "monorail"]):
            continue

        if name in seen:
            continue
        seen.add(name)

        if prefix == "transport":
            if dist is None or dist <= 2:
                text = f"nearby {name}"
            elif dist <= 5:
                text = f"close {name}"
            elif dist <= 10:
                text = f"accessible {name}"
            else:
                text = f"far {name}"
        else:
            text = name
        texts.append(text)

    if prefix:
        return prefix + " " + " ".join(texts)
    return " ".join(texts)


def split_features(text):
    """'Gym | Pool | ' -> ['gym', 'pool']; [] for NaN."""
    if pd.isna(text):
        return []
    return [i.strip().lower() for i in str(text).split('|') if i.strip()]


def merge_dedup_lists(*lists):
    """Concatenate lists, drop empty items and duplicates, keep order."""
    return list(dict.fromkeys(item.strip() for lst in lists for item in lst if item.strip()))


def trim_text(text, max_words=250):
    """First max_words (250) words of the text."""
    return " ".join(str(text).split()[:max_words])


LOCATION_COLS = ['education', 'transport', 'shopping_centre', 'commercial_hub', 'hospital', 'tourist']

# intermediate / raw text columns removed at the end
TEXT_DROP_COLUMNS = [
    'locality_avg_rent', 'locality_avg_buy', 'tech_spec', 'usp', 'overall',
    'transportation_hubs', 'amenities',
]


def add_web_text_features(df: pd.DataFrame, webscraped_df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge the web-scraped text by id (left join) and build the text columns used by the recommender/UI.
    means the following columns are added or cleaned:
    - rent_min, rent_max: average rent range of the locality, in ₹ per sqft per month (eg: 37, 60)
    - buy_min, buy_max: average buy price range of the locality, in ₹ per sqft (eg: 13400, 22400)
    - positive, needs_improvement: review text, cleaned in place
    - transportation_hubs_clean: stations with full words (rs -> railway station, ...)
    - amenities_text: unique amenity names from the am_* columns, in column order
    - nearest_text: combined text of nearby places (education, transport, shopping, commercial, hospital, tourist),
      TF-IDF filtered, max 250 words
    - features_text: combined text of tech specs, USPs and the overall review, TF-IDF filtered, max 250 words
    Removes the raw / intermediate columns: locality_avg_rent, locality_avg_buy, tech_spec, usp, overall,
    transportation_hubs, amenities, the 6 place columns, the am_* columns and AP_Pjt_URL.
    All column names are lowercased.
    """
    merged = pd.merge(df, webscraped_df, on="id", how="left")
    merged = merged.drop(columns=['AP_Pjt_URL'], errors='ignore')  # main data already has ap_pjt_url
    merged.columns = merged.columns.str.lower()

    # rent / buy price ranges of the locality
    merged[['rent_min', 'rent_max']] = merged['locality_avg_rent'].apply(lambda x: pd.Series(extract_range(x)))
    merged[['buy_min', 'buy_max']] = merged['locality_avg_buy'].apply(lambda x: pd.Series(extract_range(x)))

    # reviews
    merged['positive'] = merged['positive'].apply(clean_review)
    merged['needs_improvement'] = merged['needs_improvement'].apply(clean_review)
    overall_clean = merged['overall'].apply(clean_overall)

    # transportation hubs with full words
    merged['transportation_hubs_clean'] = merged['transportation_hubs'].apply(clean_transport)

    # amenities: unique amenity names from the am_* columns (in column order, so the
    # text is the same on every run - the old code used set() and the order changed)
    amenity_cols = [col for col in merged.columns if col.startswith('am_')]

    def get_amenities(row):
        """Unique amenity names of one row from the am_* columns, in column order (lowercase, '/' and '-' -> space)."""
        names = []
        for col in amenity_cols:
            val = row[col]
            if pd.notna(val) and str(val).strip() != "":
                names.append(str(val).strip().lower().replace('/', ' ').replace('-', ' '))
        return list(dict.fromkeys(names))

    merged['amenities_text'] = merged.apply(get_amenities, axis=1).apply(' '.join)

    # nearby places -> one text
    location_text = {}
    for col in LOCATION_COLS:
        prefix = "transport" if col == "transport" else ""
        location_text[col] = merged[col].apply(parse_places).apply(lambda x: location_to_text(x, prefix=prefix))
    merged['nearest_text'] = (
        location_text['education'].fillna('') + ' ' +
        location_text['transport'].fillna('') + ' ' +
        location_text['shopping_centre'].fillna('') + ' ' +
        location_text['commercial_hub'].fillna('') + ' ' +
        location_text['hospital'].fillna('') + ' ' +
        location_text['tourist'].fillna('')
    )

    # project features: tech specs + USPs + overall review sentences, deduplicated
    tech_spec_list = merged['tech_spec'].apply(split_features)
    usp_list = merged['usp'].apply(split_features)
    overall_list = overall_clean.apply(lambda x: re.split(r'[.]', x) if pd.notna(x) else [])
    features_list = [merge_dedup_lists(a, b, c) for a, b, c in zip(tech_spec_list, usp_list, overall_list)]
    merged['features_text'] = [' '.join(x) for x in features_list]

    for col in ['nearest_text', 'features_text', 'amenities_text']:
        merged[col] = merged[col].apply(clean_text).apply(remove_fluff)

    # keep only informative words in the long text columns, then cap the length
    merged['features_text'] = apply_tfidf_filter(merged['features_text']).apply(trim_text)
    merged['nearest_text'] = apply_tfidf_filter(merged['nearest_text']).apply(trim_text)

    return merged.drop(columns=TEXT_DROP_COLUMNS + LOCATION_COLS + amenity_cols, errors='ignore')


# =====================================================
# FULL PIPELINE
# =====================================================
def perform_property_data_cleaning_rec(data: pd.DataFrame, webscraped_df: pd.DataFrame) -> pd.DataFrame:
    """
    Full recommender cleaning: raw data + web-scraped text -> the data saved to final_cleaned_rec_data.csv.
    means shared basic_cleaning(training=True), rename lattitude -> latitude, transportation hubs, price_range,
    drop unused columns, then the web-scraped text features.
    """
    logger.info("Starting recommendation data cleaning pipeline")

    # 1. shared cleaning (same rows/values as the price model)
    df = basic_cleaning(data, training=True)
    df = df.rename(columns={'lattitude': 'latitude'})

    # 2. recommender-only steps
    df = add_transportation_hubs(df)
    df = add_price_range(df)
    df = df.drop(columns=REC_DROP_COLUMNS, errors='ignore')
    df = add_web_text_features(df, webscraped_df)

    logger.info(f"Recommendation data cleaned | shape: {df.shape}")
    return df


if __name__ == "__main__":
    root_path = Path(__file__).parent.parent.parent

    cleaned_data_save_dir = root_path / "data" / "cleaned"
    cleaned_data_save_dir.mkdir(parents=True, exist_ok=True)
    cleaned_data_save_path = cleaned_data_save_dir / "final_cleaned_rec_data.csv"

    data_load_path = root_path / "data" / "raw" / "f_original magicbricks cleaned 12022 data.csv"
    webscraped_data_path = root_path / "data" / "raw" / "magic_text_webscrapping.csv"

    df = load_data(data_load_path)
    webscraped_df = pd.read_csv(webscraped_data_path, encoding='latin1')
    logger.info(f"Web-scraped data loaded | shape: {webscraped_df.shape}")

    cleaned_df = perform_property_data_cleaning_rec(df, webscraped_df)
    cleaned_df.to_csv(cleaned_data_save_path, index=False)
    logger.info(f"Recommendation data saved to {cleaned_data_save_path} | shape: {cleaned_df.shape}")
