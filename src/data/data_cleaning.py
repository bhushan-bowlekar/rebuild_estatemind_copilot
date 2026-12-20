# ===============================
# data_cleaning.py
# ===============================
#
# ONE cleaning module used by BOTH:
#   1. DVC training pipeline  -> python -m src.data.data_cleaning
#                                (perform_property_data_cleaning(df, training=True))
#   2. FastAPI app.py         -> perform_property_data_cleaning(X_raw)   (training=False)
#
# Every column transformation is identical in both modes, so the API sees
# exactly the same features the model was trained on.
# Invalid rows (unsupported area unit, project size out of range, rent/other,
# apartment, known bad ids) are dropped in BOTH modes.
# The only training-only steps are:
#   - price parsing / dropping rows without price (the API has no price)
#   - the "extra all-NaN columns" check (it removes columns, not rows; on one
#     API row it would delete real feature columns)
# In prediction mode perform_property_data_cleaning raises InvalidPropertyError
# with the reason when every input row was dropped.
#
# basic_cleaning() is also SHARED with the recommender
# (src/recommender/data_cleaning_rec.py). It returns the full cleaned table;
# select_price_columns() then keeps only the price model's columns. A few
# columns are kept in basic_cleaning only for the recommender
# (bhk_type, ap_pjt_url, costpersqft, am_* amenity columns) and are dropped
# for the price model in select_price_columns().
# ===============================


import numpy as np
import pandas as pd
import re
from pathlib import Path
import ast
import logging

# =====================================================
# LOGGER SETUP
# =====================================================
logger = logging.getLogger("property_data_cleaning")
logger.setLevel(logging.INFO)

handler = logging.StreamHandler()
handler.setLevel(logging.INFO)

formatter = logging.Formatter(
    fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
handler.setFormatter(formatter)

if not logger.handlers:
    logger.addHandler(handler)


# Columns that are empty in the raw training data. They are dropped by name so
# that a single API row (where almost every column is empty) is treated the same way.
ALL_NAN_COLUMNS = [
    'bb_unfurnished', 'leftbb_unfurnished',
    'bb_semi-furnished', 'leftbb_semi-furnished',
    'bb_furnished', 'leftbb_furnished',
    '5 bhk villa', 'many_plot area'
]


# =====================================================
# HELPERS
# =====================================================
def text_col(df: pd.DataFrame, col: str) -> pd.Series:
    """
    Return a column as object dtype so the .str accessor always works.
    In training the column is already text; in the API a single empty value
    arrives as float NaN, which would break .str. Values are not changed.
    """
    if col not in df.columns:
        df[col] = np.nan
    return df[col].astype(object)


class InvalidPropertyError(ValueError):
    """Raised in prediction mode when the input property is removed by cleaning."""


def drop_rows(df: pd.DataFrame, bad_mask: pd.Series, reason: str, dropped_reasons: list) -> pd.DataFrame:
    """Drop rows where bad_mask is True (same in training and prediction) and record why."""
    bad_mask = bad_mask.fillna(False).astype(bool)
    if not bad_mask.any():
        return df
    logger.info(f"Dropping {int(bad_mask.sum())} rows: {reason}")
    dropped_reasons.append(reason)
    return df[~bad_mask]


def convert_price_to_cr(val):
    """
    Convert a raw price string to Crore, e.g. '₹85 Lac' -> 0.85, '₹1.2 Cr' -> 1.2.
    Single source of the price rule: used for the training target here and by
    scripts/sample_predictions.py to show the actual price.
    """
    if isinstance(val, str):  # check if value is a string
        parts = val.replace('₹', '').split()  # remove ₹ and split into amount and unit
        if len(parts) == 2:  # ensure both amount and unit exist
            amount, unit = parts
            amount = float(amount)
            return amount / 100 if unit.lower() == 'lac' else amount  # convert lac to Cr
    return None  # return None if invalid


# =====================================================
# LOAD DATA
# =====================================================
def load_data(data_path: Path) -> pd.DataFrame:
    """Read the raw CSV into a DataFrame (logs the shape; raises FileNotFoundError if the file is missing)."""
    try:
        logger.info(f"Loading data from: {data_path}")
        df = pd.read_csv(data_path)
        logger.info(f"Data loaded successfully | Shape: {df.shape}")
        return df
    except FileNotFoundError:
        logger.error("Input data file not found.")
        raise

# =====================================================
# BASIC CLEANING
# =====================================================
def basic_cleaning(data: pd.DataFrame, training: bool = False) -> pd.DataFrame:
    """
    Shared cleaning of the raw MagicBricks data: the full cleaned table for the price model AND the recommender.
    means Lowercases column names, parses price (training=True only), area, project size, location, floors and amenities,
    adds nearby-place features (mean / min km, count within 2 km), distance to the city centre and the ratio features,
    and drops invalid rows (unsupported area unit, project size outside 0.005-1000 acres, rent/other, apartment, known bad ids).
    Why rows were dropped is kept in df.attrs["dropped_reasons"] (used for the API error message).
    select_price_columns() then keeps only the price model's columns.
    """
    logger.info(f"Starting basic property data cleaning | training={training}")
    dropped_reasons = []  # why rows were dropped (used for the API error message)
    df = data.copy()

    if df.empty:
        raise ValueError("No input rows provided.")

    #convert column names into lowercase
    df.columns = df.columns.str.lower()

    # If two input columns become the same name after lowercasing (can happen with
    # API payloads), merge them into one column keeping the first non-null value.
    duplicate_cols = df.columns[df.columns.duplicated()].unique().tolist()
    if duplicate_cols:
        logger.warning(f"Duplicate columns after lowercasing, merging: {duplicate_cols}")
        merged = {col: df.loc[:, df.columns == col].bfill(axis=1).iloc[:, 0] for col in duplicate_cols}
        df = df.loc[:, ~df.columns.duplicated()].copy()
        for col, values in merged.items():
            df[col] = values

    #drop unwanted columns
    # ('bhk_type' and 'ap_pjt_url' are kept for the recommender; select_price_columns drops them)
    df = df.drop(['@id','@type','locality_url','md_booking amount','md_loan offered','ap_price','ap_price per sqft','ap_configuration',
              'ap_ratings','ap_reviews_by','headings_with_ratings','aboutpjt_bhk','2 bhk flat',
              '3 bhk flat','1 bhk flat','studio apartment','4 bhk flat','5 bhk flat', 
              'multistorey apartment', '3 bhk villa', '4 bhk villa', 'residential plot', '2 bhk builder', '3 bhk builder','4 bhk penthouse','5 bhk penthouse', 
              '6 bhk flat','rent','commercial office space','3 bhk penthouse'],axis=1,errors="ignore")

    # --- Rename columns for clarity ---
    df = df.rename(columns={
        'md_water availability': 'water_availability_hours',
        'locality_url_review': 'locality_review_count',
        'liv_environment': 'environment_rating',
        'liv_commuting': 'commuting_rating',
        'liv_places of interest': 'places_of_interest_rating',
        'aboutpjt_launch date': 'project_launch_date',
        'locality_url_rating': 'locality_rating'
    })

    #drop duplicate rows
    df = df.drop_duplicates()

    # These raw columns were only used for features that are dropped at the end
    # (emi, powercut_hours, authority_approval_clean, rera_id_grouped,
    # nearby_landmarks, price_category), so they are dropped here instead.
    df = df.drop(columns=['emi', 'md_status of electricity', 'md_authority approval', 'md_rera id', 'md_landmarks'],
                 errors="ignore")

    #delete columns which have all nan values (fixed list, so one API row behaves like training)
    df = df.drop(columns=ALL_NAN_COLUMNS, errors="ignore")
    if training:
        extra_empty = df.columns[df.isna().all()].tolist()
        if extra_empty:
            logger.warning(f"Extra all-NaN columns in training data, dropping: {extra_empty}. Add them to ALL_NAN_COLUMNS.")
            df = df.drop(columns=extra_empty)

    # make all string column values lowercase
    text_cols = df.select_dtypes(include=['object', 'str']).columns
    df[text_cols] = df[text_cols].apply(
        lambda col: col.map(lambda x: x.lower() if isinstance(x, str) else x)
    )

    # make sure every raw column used below exists (API payloads may omit some)
    required_raw_cols = [
        'numberofrooms', 'bb_beds', 'leftbb_beds', 'bb_bed', 'leftbb_bed',
        'bb_baths', 'leftbb_baths', 'bb_bath', 'leftbb_bath',
        'bb_covered-parking', 'leftbb_covered-parking', 'many_car parking', 'leftmany_car parking',
        'many_carpet area', 'leftmany_carpet area', 'leftmany_super built-up area', 'many_super built-up area', 'area',
        'many_floor', 'leftmany_floor', 'md_floors allowed for construction',
        'many_lifts', 'md_lift', 'leftmany_lifts', 'many_lift', 'leftmany_lift',
        'bb_balcony', 'leftbb_balcony', 'bb_balconies', 'leftbb_balconies',
        'geo', 'aboutpjt_project size', 'water_availability_hours',
        'environment_rating', 'commuting_rating', 'places_of_interest_rating', 'project_launch_date',
        'many_developer', 'leftmany_developer', 'ap_buildr', 'ap_pjt_name', 'many_project', 'leftmany_project',
        'md_furnishing', 'many_furnished status', 'leftmany_furnished status', 'address', 'md_address',
        'many_transaction type', 'leftmany_transaction type', 'many_status', 'leftmany_status',
        'md_age of construction', 'md_additional rooms', 'leftmany_facing', 'many_facing',
        'potentialaction', 'md_overlooking', 'name', 'id',
    ]
    for c in required_raw_cols:
        if c not in df.columns:
            df[c] = np.nan

    #--------------------------------------------------------------------------------------------------------------------------------------------------------------
    #function 1
    def check_more_than_one_value_in_column(df, cols, new_col_name, col_name):  
        """
        Combine several source columns into one, taking the first non-NaN value per row.
        (Original code left the whole column as lists if any row had conflicting values;
        that never happened in training data, and lists would break the model, so we
        now log the conflict and still take the first value.)
        """
        df[new_col_name] = df[cols].notna().sum(axis=1) > 1
        values = [list(v) for v in zip(*[df[col] for col in cols])]

        for index, row in zip(df.index, values):
            non_nan_vals = [val for val in row if pd.notna(val)]
            if len(set(non_nan_vals)) > 1:
                logger.warning(f"{col_name}: row {index} has multiple distinct values {row}, using the first one")

        df[col_name] = [next((val for val in row if pd.notna(val)), None) for row in values]

    #--------------------------------------------------------------------------------------------------------------------------------------------------------------
    
    #function2
    def combine_first_valid(df, source_cols, new_col_name):
        """
        Create a new column with the first valid (non-null, non-'nan', non-empty) value 
        across the specified source columns. Missing stays NaN (never the string 'nan').
        """
        combined = df[source_cols].apply(
            lambda row: next(
                (str(x) for x in row if pd.notna(x) and str(x).strip().lower() != 'nan' and str(x).strip() != ''),
                np.nan
            ),
            axis=1
        ).astype(object)

        # Normalize the new column's casing and whitespace
        df[new_col_name] = combined.map(lambda x: x.strip().lower() if isinstance(x, str) else np.nan)

        # Drop the source columns
        df = df.drop(columns=source_cols)
    
        return df

    #--------------------------------------------------------------------------------------------------------------------------------------------------------------
    # numerical column
    #--------------------------------------------------------------------------------------------------------------------------------------------------------------

    #price (target) - training only. The API has no price, so it is removed there.
    if training:
        df['price'] = df['price'].apply(convert_price_to_cr).astype('float64')

        # Drop rows with missing prices
        df = df.dropna(subset=['price'])
    else:
        df = df.drop(columns=['price'], errors="ignore")

    #--------------------------------------------------------------------------------------------------------------------------------------------------------------
    
    #bed
    check_more_than_one_value_in_column(df, ['numberofrooms', 'bb_beds', 'leftbb_beds', 'bb_bed','leftbb_bed'], 'multi_bed_filled','bed')  

    #--------------------------------------------------------------------------------------------------------------------------------------------------------------
    
    #bath
    check_more_than_one_value_in_column(df, ['bb_baths', 'leftbb_baths', 'bb_bath', 'leftbb_bath'], 'multi_bath_filled','bath')  

    #--------------------------------------------------------------------------------------------------------------------------------------------------------------
    
    #parking
    # 'many_car parking' / 'leftmany_car parking' are text like "1 covered, 2 open" -> sum of all digits
    for col in ['leftmany_car parking', 'many_car parking']:
        df[col] = df[col].apply(
            lambda x: sum(map(int, re.findall(r'\d+', str(x)))) if pd.notna(x) else np.nan
        )

    parking_cols = ['bb_covered-parking', 'leftbb_covered-parking', 'many_car parking', 'leftmany_car parking']
    df[parking_cols] = df[parking_cols].apply(pd.to_numeric, errors="coerce")

    # Take max across the four parking columns (NaN if all are NaN)
    df['parking'] = df[parking_cols].max(axis=1, skipna=True)

    #--------------------------------------------------------------------------------------------------------------------------------------------------------------
    
    #area

    def leading_number(x):
        """extracts the number at the start of a text value and returns it as a float."""
        if isinstance(x, str):
            m = re.match(r'^([\d,\.]+)', x)
            if m:
                return float(m.group(1).replace(',', ''))
        return np.nan

    #combine_first Update null elements with value in the same location in other.
    area_work = text_col(df, "many_carpet area").combine_first(text_col(df, "leftmany_carpet area")).astype(object)
    df["carpet_area"] = area_work.apply(leading_number) # Extract leading number from the string
    df['area_unit'] = area_work.str.extract(r'/([^/]+)$')[0] # Extract unit from the end of the string

    # Combine super built-up area
    super_work = text_col(df, "leftmany_super built-up area").combine_first(text_col(df, "many_super built-up area")).astype(object)
    df['initial_unit'] = super_work.apply( # Extract unit from the end of the string
        lambda x: ''.join([char for char in x[re.match(r'\d+', x).end():] if char.isalpha()])[:4]
        if isinstance(x, str) and re.match(r'\d+', x) else None
    )
    df["super_build_up_area"] = super_work.apply(leading_number)
    df['super_built_up_area_unit'] = super_work.str.extract(r'/([^/]+)$')[0]

    # Final feature selection with combine_first
    df['f_area'] = df["carpet_area"].combine_first(df["super_build_up_area"]).astype(float)

    # Fill missing values from 'area' column
    raw_area = text_col(df, 'area')
    use_raw_area = df['f_area'].isna() & raw_area.notna()
    raw_area_value = raw_area.str.extract(r'([\d,\.]+)')[0].str.replace(',', '').astype(float) # Extract leading number and convert to float
    df['f_area'] = np.where(use_raw_area, raw_area_value, df['f_area'])

    # Listing cost per sqft (for the recommender only): the "₹x/sqft" in the area
    # text, or price / area when the area came from the raw 'area' column.
    # It comes from the asking price, so it exists only when price is known
    # (training data) and select_price_columns drops it for the price model.
    if training:
        carpet_cps = area_work.str.extract(r'₹([\d,\.]+)')[0].str.replace(',', '').astype(float)
        super_cps = super_work.str.extract(r'₹([\d,\.]+)')[0].str.replace(',', '').astype(float)
        price_cps = np.round(df['price'] * (10**7) / raw_area_value, 2)
        df['costpersqft'] = np.where(use_raw_area, price_cps, carpet_cps.combine_first(super_cps))

    # Unsupported units (sqm / kanal carpet area, sqms / sqyr super built-up area)
    bad_units = df['area_unit'].isin(['sqm', 'kanal']) | df['initial_unit'].isin(['sqms', 'sqyr'])
    df = drop_rows(df, bad_units, "unsupported area unit (sqm/kanal/sqms/sqyr)", dropped_reasons)

    # Drop intermediate columns
    cols_to_drop = [
        'many_carpet area', 'leftmany_carpet area', 'leftmany_super built-up area', 'many_super built-up area', 'area',
        'carpet_area', 'area_unit', 'initial_unit', 'super_build_up_area', 'super_built_up_area_unit',
    ]
    df = df.drop(columns=cols_to_drop)

    df = df.rename(columns={'f_area':'area'})

    df['area'] = df['area'].astype('float64')

    #After analyzing, found some errors in the area column; hence, dropped the rows with the below id's
    df = drop_rows(df, df['id'].isin([
            'cardid13695470', 'cardid72545677', 'cardid71119645',
            'cardid46503375', 'cardid48667071', 'cardid72200975',
            'cardid70294971', 'cardid70608749', 'cardid72754063',
            'cardid72078141', 'cardid71460761', 'cardid45089373',
            'cardid71419541', 'cardid72848693', 'cardid73238137',
            'cardid70201319','cardid72749881','cardid60135579'
        ]), "known area error id", dropped_reasons)

    #--------------------------------------------------------------------------------------------------------------------------------------------------------------
    
    #total_floor and flat_on_floor
    #combine_first Update null elements with value in the same location in other.
    floor_work = df['many_floor'].combine_first(df['leftmany_floor']).astype(str)

    flat_on_floor = floor_work.apply(lambda x: str(x).split('(')[0].strip() if '(' in str(x) else None) # Extract the part before '('
    total_floor = floor_work.apply(lambda x: str(x).split('(')[1].strip() if '(' in str(x) else None).astype(object) # Extract the part after '(' and convert to object type

    total_floor = total_floor.str.extract(r'(\d+)')[0].astype(float) # Extract leading number and convert to float
    # flat_on_floor first, then total_floor (keeps the original column order)
    flat_on_floor = flat_on_floor.replace({'lower basement': -1, 'upper basement': -2, 'ground': 0})
    df['flat_on_floor'] = pd.to_numeric(flat_on_floor, errors="coerce").astype('float64') # Convert to float64

    df['total_floor'] = np.where( # Fill total_floor with md_floors allowed for construction if total_floor is NaN and md_floors allowed for construction is not NaN
        pd.isna(total_floor) & pd.notna(df['md_floors allowed for construction']),
        df['md_floors allowed for construction'],
        total_floor
    )

    #--------------------------------------------------------------------------------------------------------------------------------------------------------------
    
    #lift
    check_more_than_one_value_in_column(df, ['many_lifts', 'md_lift', 'leftmany_lifts', 'many_lift','leftmany_lift'], 'multi_lift_filled','lift') # Check for multiple values in lift columns

    #--------------------------------------------------------------------------------------------------------------------------------------------------------------
    
    #balcony
    #combine_first Update null elements with value in the same location in other.
    df['balcony'] = (
        df['bb_balcony']
        .combine_first(df['leftbb_balcony'])
        .combine_first(df['bb_balconies'])
        .combine_first(df['leftbb_balconies'])
    )
    #--------------------------------------------------------------------------------------------------------------------------------------------------------------
    
    #longitude and lattitude
    geo = text_col(df, 'geo')
    df['lattitude'] = pd.to_numeric(geo.str.split(',').str[1].str.split(':').str[1].str.strip(" '\""), errors="coerce")
    df['longitude'] = pd.to_numeric(geo.str.split(',').str[2].str.split(':').str[1].str.strip(" '\"}"), errors="coerce")
    
    #--------------------------------------------------------------------------------------------------------------------------------------------------------------
    
    #project_in_acres
    # Conversion function for different units to acres
    def convert_to_acres(value):
        """
        Project size text -> acres (rounded to 4 decimals).
        means '2.5 acre' -> 2.5, '4047 sq-m' -> 1.0, '2 hectare' -> 4.9421; sq-ft and sq-yrd are converted too;
        a plain number is taken as sq-ft; anything else -> NaN.
        """
        if isinstance(value, str):  # Check if the value is a string
            if 'acre' in value:
                acres = float(value.replace('acre', '').strip())
                return round(acres, 4)  
            elif 'sq-m' in value:
                sqm = float(value.replace('sq-m', '').strip())
                return round(sqm * 0.000247105, 4)  
            elif 'sq-ft' in value:
                sqft = float(value.replace('sq-ft', '').strip())
                return round(sqft * 0.0000229568, 4)  
            elif 'hectare' in value:
                hectares = float(value.replace('hectare', '').strip())
                return round(hectares * 2.47105, 4)  
            elif 'sq-yrd' in value:
                sq_yrd = float(value.replace('sq-yrd', '').strip())
                return round(sq_yrd * 0.000836127, 4)  
        elif isinstance(value, (int, float)):  # If value is numeric
            return round(value * 0.0000229568, 4)  
        return np.nan

    # Apply the conversion to the column
    df['project_in_acres'] = pd.to_numeric(df['aboutpjt_project size'].apply(convert_to_acres), errors="coerce")

    # project size must be between 0.005 and 1000 acres
    bad_acres = (df["project_in_acres"] > 1000) | (df["project_in_acres"] <= 0.005)
    df = drop_rows(df, bad_acres, "project size outside 0.005-1000 acres", dropped_reasons).copy()

    #--------------------------------------------------------------------------------------------------------------------------------------------------------------

    #water_availability_hours
    df['water_availability_hours'] = pd.to_numeric(text_col(df, 'water_availability_hours').str.split(' ').str[0], errors='coerce') # Extract leading number and convert to float
    
    #--------------------------------------------------------------------------------------------------------------------------------------------------------------
    
    #environment_rating, commuting_rating, places_of_interest_rating  ("4.2/5" -> 4.2)
    for col in ['environment_rating', 'commuting_rating', 'places_of_interest_rating']:
        df[col] = pd.to_numeric(text_col(df, col).str.split('/').str[0], errors='coerce')

    #--------------------------------------------------------------------------------------------------------------------------------------------------------------

    #project_launch_date
    # Convert to datetime
    df['project_launch_date'] = pd.to_datetime(df['project_launch_date'], format='%b-%y', errors="coerce")
    
    # Extraction date
    extract_date = pd.to_datetime('2024-12-01')
    
    # Calculate age directly in months
    df['project_age_months'] = (extract_date.year - df['project_launch_date'].dt.year) * 12 + \
                               (extract_date.month - df['project_launch_date'].dt.month)

    df = df.drop(columns='project_launch_date')
    
    #--------------------------------------------------------------------------------------------------------------------------------------------------------------
    #categorical column
    #--------------------------------------------------------------------------------------------------------------------------------------------------------------
    
    #builder
    df = combine_first_valid(
        df,
        source_cols=['many_developer','leftmany_developer','ap_buildr'],
        new_col_name='builder'
    )

    def standardize_property_name(name): # Standardize property names to a single consistent name
        """
        Standardize property names to a single consistent name.
        """
        # Define a mapping of possible variations to standardized names
        mapping = {
            "a&o realty / a and o realty / a & o realty ltd.": "a&o realty",
            "adhiraj constructions / adhiraj constructions pvt. ltd.": "adhiraj constructions",
            "arihant superstructures ltd / arihant superstructures ltd.": "arihant superstructures ltd",
            "bharat infrastructure & engineering pvt. ltd. / bharat infrastructure and engineering": "bharat infrastructure & engineering",
            "bhoomi group / bhoomi / bhoomi properties": "bhoomi group",
            "choice group of companies / choice group": "choice group",
            "darshan properties / darshan properties group": "darshan properties",
            "dev land housing / dev land housing ltd.": "dev land housing",
            "ecohomes / eco homes": "ecohomes",
            "gundecha developers / gundecha / gundecha developing milestone /gundecha group": "gundecha group",
            "hiranandani communities / hiranandani constructions / hiranandani developers / hiranandani group / house of hiranandani": "hiranandani group",
            "k raheja realty/ k. raheja realty": "k raheja realty",
            "krishna enterprise / krishna enterprises": "krishna enterprise",
            "l & t realty / l&t realty": "l&t realty",
            "lodha / lodha group": "lodha group",
            "lok housing group / lok group": "lok housing group",
            "lokhandwala builders / lokhandwala constructions / lokhandwala construction industries pvt. ltd. / lokhandwala group": "lokhandwala group",
            "lokhandwala infrastructure": "lokhandwala infrastructure",
            "lotus logistic and developers / lotus logistics & developer pvt ltd": "lotus logistics",
            "neelam realtors / neelam realtors pvt. ltd.": "neelam realtors",
            "neelsidhi group / neelsidhi": "neelsidhi group",
            "nirmal lifestyle / nirmal life style": "nirmal lifestyle",
            "omkar realtors and developers pvt. ltd. / omkar realtors": "omkar realtors",
            "parinee developers / parinee group": "parinee group",
            "platinum group / platinum group builders / platinum constructions": "platinum group",
            "prescon group / prescon": "prescon group",
            "puraniks builders / puranik builders ltd. / puranik group": "puraniks group",
            "r k builders / r k builders and developers": "r k builders",
            "qualcon properties llp / qualcon": "qualcon",
            "raheja universal (pvt.) ltd. / raheja universal pvt. ltd.": "raheja universal",
            "raheja developers / raheja developers ltd.": "raheja developers",
            "raj realty group / raj realty": "raj realty group",
            "rashmi housing pvt. ltd. / rashmi housing": "rashmi housing",
            "ravi group of builders and developers / ravi group": "ravi group",
            "rna / rna ng builders / rna corp / rna group": "rna group",
            "rohan lifescapes / rohan lifescapes ltd.": "rohan lifescapes",
            "romell group / romell real estate pvt. ltd.": "romell group",
            "rustomjee / rustomjee developers": "rustomjee",
            "sahajanand developers / sahajanand infrastructure pvt. ltd.": "sahajanand developers",
            "sainath developers / sainath group": "sainath developers",
            "sapphire group and builder / sapphire group": "sapphire group",
            "saptashree builders & developers / sapta shree builders & developers": "saptashree",
            "shapoorji pallonji real estate / shapoorji pallonji group": "shapoorji pallonji group",
            "sheth creators / sheth creators pvt. ltd.": "sheth creators",
            "shree ostwal builders ltd. / shree ostwal builders and developers": "shree ostwal builders",
            "shreedham builders and developers / shreedham group": "shreedham group",
            "shreeji construction / shreeji group / shreeji group builder and developer": "shreeji group",
            "smgk associates / smgk group": "smgk group",
            "space india / space india builders & developers": "space india",
            "spenta builders / spenta corp. pvt. ltd.": "spenta",
            "sugee realty & developers (india) pvt. ltd. / sugee group": "sugee group",
            "swastik realtors / swastik group builders & developers": "swastik",
            "tharwani realty / tharwani group": "tharwani group",
            "titanium group / titanium builders and developers": "titanium group",
            "today global homes / today global builders & developers": "today global",
            "transcon developers / transcon group": "transcon group",
            "tridhaatu realty / tridhaatu realty & infra pvt. ltd.": "tridhaatu realty",
            "vaibhavlaxmi builders & developers / vaibhavlaxmi builders and developers / vaibhav laxmi developers": "vaibhavlaxmi builders",
            "vbhc value homes pvt. ltd. / vbhc": "vbhc",
            "vihang infrastructure pvt ltd / vihang group": "vihang group",
            "vinay unique developers / vinay unique group": "vinay unique group"
        }
    
        # Handle null or missing values
        if not isinstance(name, str):
            return name
    
        # Normalize input name (e.g., lowercase, strip whitespace)
        normalized_name = name.strip().lower()
    
        # Standardize using the mapping
        for key, value in mapping.items():
            variations = key.split(" / ")
            if normalized_name in variations:
                return value
    
        # Return the original name if no match is found
        return name
    
    # Apply the function to the 'builder' column of a DataFrame
    df['builder'] = df['builder'].apply(standardize_property_name)

    #--------------------------------------------------------------------------------------------------------------------------------------------------------------
    
    #project_name
    df = combine_first_valid(
        df,
        source_cols=['ap_pjt_name', 'many_project', 'leftmany_project'],
        new_col_name='project_name'
    )

    #--------------------------------------------------------------------------------------------------------------------------------------------------------------
    
    #furnish
    df = combine_first_valid(
        df,
        source_cols=['md_furnishing','many_furnished status','leftmany_furnished status'],
        new_col_name='furnish'
    )

    #--------------------------------------------------------------------------------------------------------------------------------------------------------------
    
    #city
    df = df.rename(columns={'address':'wholeaddress'})

    def parse_address(x): # Parse address column into a dictionary
        """
        'address' is a dict, or the text of a dict in the CSV. Keys and string values
        are lowercased (the CSV text was already lowercased above; an API dict is not).
        """
        if isinstance(x, str):
            x = ast.literal_eval(x)
        if not isinstance(x, dict):
            return {}
        return {str(k).lower(): (v.lower() if isinstance(v, str) else v) for k, v in x.items()}

    # Convert string representation of dictionaries to actual dictionaries
    df["wholeaddress"] = df["wholeaddress"].apply(parse_address)

    # Extract 'addressregion' into a new column
    df['city'] = df['wholeaddress'].apply(lambda x: x.get('addressregion'))

    #rename
    df = df.rename(columns={'md_address':'address'})

    #--------------------------------------------------------------------------------------------------------------------------------------------------------------

    #location
    # Extract 'addresslocality' into a new column
    df["location"] = df["wholeaddress"].apply(lambda x: x.get("addresslocality", ""))
    
    #make rd as road in address column
    df['address'] = df['address'].astype(str).str.replace(r'\brd\b', 'road', regex=True)
    
    #if below values match found in address column,then update location with the matched value
    
    lst = [
        "mira road east", "mira road west", "mira rd east", "mira rd west",
        "vile parle east", "vile parle west", "lower parel west", "lower parel east",
        "new panvel east", "new panvel west", "grand road east", "grand road west",
        "charni road east", "charni road west", "grand rd east", "grand rd west",
        "charni rd east", "charni rd west", "kanjur marg east", "kanjur marg west",
        "mira bhayandar east", "mira bhayandar west", "marine lines east", "marine lines west",
        "ram mandir west", "ram mandir east", "vasai road west", "vasai road east",
        "matunga road west", "matunga road east", "vasai rd west", "vasai rd east",
        "matunga rd west", "matunga rd east", "rajendra nagar west", "rajendra nagar east",
        "tilak nagar west", "tilak nagar east", "diva station east", "diva station west",
        "ville parla west", "ville parla east", "lower pare west", "lower pare east",
        "mumbai central east", "mumbai central west"
    ]
    # Step 1: Filter NaN rows
    df_nan1 = df[df['location'].isna()].copy()
    
    # Step 2 & 3: Match with lst and update location
    for index, row in df_nan1.iterrows():
        for loc in lst:
            if loc in row['address'].lower():  # Case insensitive match
                df.at[index, 'location'] = loc
                break  # Stop at first match

    # Function to extract "<name> east" or "<name> west" from 'address'
    def extract_location(address):
        """Address -> '<word> east' or '<word> west' (eg: 'flat 5, thane west' -> 'thane west'); NaN if not found."""
        # Use regex to find a word followed by 'east' or 'west'
        match = re.search(r'(\w+)\s+(east|west)', address, re.IGNORECASE)
        if match:
            return f"{match.group(1)} {match.group(2)}"
        return np.nan  # If no match, return NaN
    
    # Filter the rows where 'location' is NaN
    df_nan2 = df[df['location'].isna()]
    
    # Apply the extract_location function only to the 'address' column in the filtered rows
    df.loc[df_nan2.index, 'location'] = df_nan2['address'].apply(extract_location)
    
    mapping = {"near naupada police station, thane, maharashtra" : "thane west",
            "new suyash chs naupada, thane, maharashtra" : "thane west",
            "marine lines, mumbai, maharashtra" : "marine lines",
            "kalher, thane, maharashtra" : "bhiwandi",
            "kanikiya beverly park mira road, mumbai, maharashtra" : "mira road east",
            "204, 2nd flr, ramraj bldg, nr. ram mandir, rajanpada - sector-27, navi mumbai, maharashtra" : "sector 27 rajanpada",
            "202 dhrmasetu plot no 2225 sec 19 koperkhairane, navi mumbai, maharashtra" : "sector 19 koperkhairane",
            "kashimira near whestran express hyway, mumbai, maharashtra" : "mira road east",
            "near burhani college mazgaon mumbai 10, mumbai, maharashtra" : "mazgaon",
            "ulwe sector 21, navi mumbai, maharashtra" : "sector 21 ulwe",
            "lakeshore greens by lodha, thane, maharashtra" : "dombivli west",
            "santa cruz, mumbai, maharashtra" : "santacruz",
            "kopar khairane, navi mumbai, maharashtra" : "koparkhairane",
            "1801, 18th floor, chunam lane, lamington road, grantroad e, mumbai 400007, mumbai, maharashtra" : "grant road east",
            "charkop village near dingeshwar talao and jalaram temple, mumbai, maharashtra" : "kandivali west",
            "sarfaraz iqbal heights, ymca road 3, near maratha mandir, mumbai central, mumbai, maharashtra" : "mumbai central",
            "panchseel heights, mahavir nagar, mumbai, maharashtra" : "kandivali west",
            "sector 5 pushpak nagar, navi mumbai, maharashtra" : "sector 5 pushpak nagar",
            "poonam park view, global city, virar, thane, maharashtra" : "virar west",
            "om ekdant soc, sec-19, koperkharine, near jummy tower, navi mumbai, maharashtra" : "sector 19 koperkharine",
            "sai vrindhavan koparkhairne., navi mumbai, maharashtra" : "koparkhairne",
            "owale, ghodbunder road, thane, maharashtra" : "thane west",
            "sector 21 ulwe, navi mumbai, maharashtra" : "sector 21 ulwe",
            "dombivli, mumbai, maharashtra" : "dombivli",
            "amber enclave - 3rd floor thakurli e, mumbai, maharashtra" : "thakurli east",
            "anath sai apartment, thane, maharashtra" : "thane west",
            "willingdon heights 32nd flr near tardeo rto tulsiwadi, mumbai, maharashtra" : "tardeo",
            "12th floor c2 wing treetops lodha upper thane mankoli bhiwandi thane maharashtra 421302, mumbai, maharashtra" : "bhiwandi",
            "chincholi phatak, mumbai, maharashtra" : "malad west",
            "kanakiya, mumbai, maharashtra" : "kandivali east",
            "puranik hometown kasarvadavli, mumbai, maharashtra" : "thane west",
            "boraivali w 401, mumbai, maharashtra" : "borivali west",
            "prabhadevi, mumbai, maharashtra" : "prabhadevi",
            "green road, thane, maharashtra" : "thane west",
            "lagoona, thane, maharashtra" : "thane west",
            "kasarvadavli, thane, maharashtra" : "thane west",
            "kasarvadavli, thane, maharashtra" : "thane west",
            "dr annie besant road, worli, mumbai, maharashtra 400018, india, mumbai, maharashtra" : "worli",
            "gorai 2, mumbai, maharashtra" : "gorai",
            "lodha casa lakeshore green khoni dombivli, nilje gaon, maharashtra 421204, india, thane, maharashtra" : "dombivli east",
            "diamind garden chembur, mumbai, maharashtra" : "chembur",
            "sector 17 kamothe, navi mumbai, maharashtra" : "kamothe",
            "highland complex, mumbai, maharashtra" : "kandivali east",
            "jerbai wadia road, near tata hospital, parel, mumbai, maharashtra" : "parel",
            "gokhale road, naupada thane, thane, maharashtra" : "naupada",
            "taloja phase 2, navi mumbai, maharashtra" : "taloja",
            "ghansoli sector 11, navi mumbai, maharashtra" : "ghansoli",
            "ramnagar, thane, maharashtra" : "thane west",
            "ram maruti, thane, maharashtra" : "thane west",
            "marine lines, mumbai, maharashtra" : "marine lines",
            "sector 12 vashi., navi mumbai, maharashtra" : "sector 12 vashi",
            "just opposite of mansarovar railway station, navi mumbai, maharashtra" : "mansarovar",
            "bhaskar colony, thane, maharashtra" : "thane west",
            "taloja phase 2, navi mumbai, maharashtra" : "taloja",
            "charkop sector 3charkop gaon, mumbai, maharashtra" : "kandivali west",
            "157, pantnagar, 1st building naidu colony, mumbai, maharashtra" : "ghatkopar east",
            "godrej chandivali, mumbai, maharashtra" : "chandivali",
            "kalwa, thane, thane, maharashtra" : "kalwa",
            "ghansoli, navi mumbai, maharashtra" : "ghansoli",
            "suncity corner seawoodnerul, navi mumbai, maharashtra" : "nerul",
            "lagoona, thane, maharashtra" : "dombivli east",
            "satyam apartment, sector 19, kharghar, navi mumbai, maharashtra" : "kharghar",
            "tilak nagar chembur, mumbai 400089., mumbai, maharashtra" : "chembur",
            "401, sai aakash co op housing society, plot no.23, sector 18, ulwe, navi mumbai, maharashtra" : "sector 18 ulwe",
            "palava casa bella gold, mumbai, maharashtra" : "palava",
            "near vitthal mandir kharigaon kalwa, thane, maharashtra" : "kalwa",
            "kharghar, navi mumbai, maharashtra" : "kharghar",
            "neral karjat, mumbai, maharashtra" : "neral",
            "pahhal avenue, mumbai, maharashtra" : "goregaon west",
            "157, naidu colony, pantnagar, mumbai, maharashtra" : "ghatkopar east",
            "mangalmurthy complex, temghar, thane, maharashtra" : "bhiwandi",
            "plot no b1b, sector 9, airoli navimumbai, mumbai, maharashtra" : "sector 9 airoli",
            "chikhloli jambul phata, thane, maharashtra" : "chikhloli",
            "bapu nagar apartment., thane, maharashtra" : "bapu nagar",
            "crown taloja by lodha, taloja bypass phata, antarli, maharashtra 421204, mumbai, maharashtra" : "taloja",
            "morya garden residency vichumbe, navi mumbai, maharashtra" : "new panvel east",
            "sec-19, navi mumbai, maharashtra" : "sector 19 navi mumbai",
            "siddhivinayak appartment airoli diva koliwada near airoli mulund bridge diva goan gavthan, navi mumbai, maharashtra" : "airoli",  
            "kalher, thane, maharashtra" : "kalher",  
            "vinay nagar, mira road, mumbai, maharashtra" : "mira road east",
            "shree siddhivinayak tower vartaknagar, thane, maharashtra" : "vartaknagar",
            "kasarwadvali godbandar road thane, thane, maharashtra" : "kasarwadvali",  
            "panvel matheran road opp balaji symphony sukapur, navi mumbai, maharashtra" : "panvel",
            "sector 19, shahbaz gaon, cbd belapur, navi mumbai, navi mumbai, maharashtra" : "cbd belapur",
            "gamdevi grant road, mumbai, maharashtra" : "gamdevi",
            "dongri sandhurst road, mumbai, maharashtra" : "dongri",
            "casa rio arebiana, thane, maharashtra" : "thane",
            "lalani dreams residency, village dahivali turfe nid, taluka karjat, mumbai, maharashtra" : "karjat",
            "lodha crown akbar camp road kolshet mumbai maharashtra, mumbai, maharashtra" : "kolshet",  
            "202 sai shruti residency plot c 30 sector 4 khanda colony new panvel 410206, navi mumbai, maharashtra" : "new panvel",  
            "casa milano 12th floor - lodha palava phase 2 dombivali kalyan, navi mumbai, maharashtra" : "dombivli",  
            "203, sunrise glory shilphata near daighar police station, navi mumbai, maharashtra" : "shilphata", 
            "dronagiri navi mumbai., mumbai, maharashtra" : "dronagiri",  
            "muthaval, thane, maharashtra" : "muthaval",  
            "sector 5 koperkhairne navi mumbai, navi mumbai, maharashtra" : "koperkhairne",  
            "304, audumber chaya chsl, patilwadi, savarkar nagar, behind thakur college, thane, maharashtra" : "thane west",
            "old panvel near savarkar chowk., navi mumbai, maharashtra" : "old panvel",  
            "opposite j p international school haranwadi naka, mahim road, palghar, palghar, maharashtra" : "palghar",
            "tower 13 2003 runwal gardens dombivali, thane, maharashtra" : "dombivli",
            "village boisar, tal palghar, dist. thane, palghar, maharashtra" : "boisar",  
            "century bazar near chroma showroom, mumbai, maharashtra" : "century bazar",  
            "d/305., palghar, maharashtra" : "palghar",  
            "e 2 303 gaurav citymira road area, mumbai, maharashtra" : "mira road east",
            "umiya darshan chs, nerul sec 50 new, navi mumbaiseawoods, navi mumbai, maharashtra" : "seawoods",  
            "rambhau mhalgi marg, besides shrushti residency, khambalpada, thakurli e, dombivli e, thane, maharashtra" : "thakurli east",
            "ramabai paradise opp garden city tawor mira road thane, mumbai, maharashtra" : "mira road",  
            "siddhivinayak florentia garden citymira bhayandar, mumbai, maharashtra" : "mira bhayandar",  
            "bonkode sector 12, navi mumbai, maharashtra" : "sector 12 bonkode",  
            "vasant villa, padmavati devi marg, iit market, powai, mumbai 400076, mumbai, maharashtra" : "powai",  
            "novapark co opp housing society ltd flat no 303 plot no 68., navi mumbai, maharashtra" : "navi mumbai",
            "mira road area, mumbai, maharashtra" : "mira road",  
            "near divya heights in sector 26 navi mumbai, navi mumbai, maharashtra" : "sector 26 navi mumbai",
            "ganesh nagar, near boisar railway starion, palghar, maharashtra" : "boisar",  
            "c-001 nand dham building kashimira mira road, mumbai, maharashtra" : "mira road east",
            "om sankalp chs, kopar road, thane 421202, thane, maharashtra" : "dombivli west",
            "svarna kojagiri, mumbai, maharashtra" : "goregaon east",
            "unique aurum, poonam garden, thane, maharashtra" : "mira road east",
            "neelkanth darshan society b-203125a near hotel panvel palaceold panvel, mumbai, maharashtra" : "old panvel",
            "mira road kanakia, thane, maharashtra" : "mira road east",
            "panvel, navi mumbai, navi mumbai, maharashtra" : "navi mumbai",
            "chitalsar manpada, thane, maharashtra" : "manpada",  
            "near raj kamal studio, parel, mumbai, maharashtra" : "parel",  
            "nilje station road, nilje, thane, maharashtra" : "nilje", 
            "flat no-604, plot no-4, sector 14, taloja, navi mumbai, maharashtra" : "taloja",  
            "jethe tower, 701, ambawadi, opp. ambawadi bus stop, borivali e. mumbai-400068, mumbai, maharashtra" : "borivali east",  
            "lodha crown viva, flat 1006, 10th flr tower 5, majiwada, thane, mumbai, maharashtra" : "majiwada",  
            "sunbeam heritage hsg soc, sector 4c, khanda colony asudgoan panvel, navi mumbai, maharashtra" : "panvel",
            "lodha upper thane, treetops, thane, maharashtra" : "upper thane",  
            "aanandi park a101 behind ganapati mandir durgesh park kalher bhiwandi, thane, maharashtra" : "kalher",  
            "a-9/201 tejaswi apt, near st. thomas church, sai baba nagar, mira road., mumbai, maharashtra" : "mira road east",
            "sector 11, next to miraj cinema, navi mumbai, maharashtra" : "sector 11",
            "aster, regency anantham, dombivli, mumbai, maharashtra" : "dombivli",  
            "chand nagar, near baba medical, thane, maharashtra" : "thane", 
            "thane majiwada lodha complex opp-water tank, thane, maharashtra" : "majiwada",  
            "near kalidas natyamamdir, mumbai, maharashtra" : "mulund west",
            "badlapur, thane, maharashtra" : "badlapur",  
            "near mittal club, palghar, maharashtra" : "palghar",  
            "shree krupa apt flat no 102 plot144145 sector10 new panvel navi mumbai, navi mumbai, maharashtra" : "new panvel",  
            "sector 20, cbd belapur opp bank of india  park, adjacent to hansraj building, navi mumbai, maharashtra" : "sector 20 cbd belapur",  
            "brahmand patlipada link road, opp tulsi hotel, thane, maharashtra" : "thane",  
            "gurukiran socity airoli sector 30 gothavali, navi mumbai, maharashtra" : "sector 30 gothavali"}
    
    # Fill "location" based on "address" matching mapping dictionary
    df.loc[df["location"].isna(), "location"] = df["address"].map(mapping)

    # Mapping dictionary
    replace_dict = {
        "bhayander": "bhayandar",
        "century Bazar": "century bazaar",
        "dombivali": "dombivli",
        "kasarwadvali": "kasarvadavali",
        "koparkhairane": "kopar khairane",
        "koparkhairne": "kopar khairane",
        "koperkhairne": "kopar khairane",
        "koperkhairane": "kopar khairane",
        "koperkharine": "kopar khairane",
        "mulund goregaon link road": "goregaon mulund link road",
        "naigoan": "naigaon",
        "nalasopara": "nala sopara",
        "nallasopara": "nala sopara",
        "palaspe phata": "palaspa",
        "palava": "palava city",
        "shil phata": "shilphata",
        "vartaknagar": "vartak nagar",
        "vileparle": "vile parle",
        "4 east": "ulhasnagar",
        "402borivali west": "borivali west",
        "adai": "adai navi mumbai"  # Careful with this if "adai" alone is meant to be corrected
    }
    
    # Function to apply mapping
    def correct_location(location):
        """Fix known wrong location names with replace_dict (eg: '402borivali west' -> 'borivali west'); NaN stays NaN."""
        for wrong, correct in replace_dict.items():
            if pd.notnull(location) and wrong.lower() in location.lower():
                # Replace wrong word with correct one (case-insensitive)
                location = location.lower().replace(wrong.lower(), correct.lower())
        return location
    
    # Apply correction function
    df['location'] = df['location'].apply(correct_location)

    location_mapping = {
        "mulund airoli road": "navi mumbai",
        "taloja bypass road": "navi mumbai",
        "panvel": "navi mumbai",
        "sector 9 airoli": "navi mumbai",
        "taloja": "navi mumbai",
        "old panvel": "navi mumbai",
        "naigaon east vasai link road": "palghar",
        "naigaon palghar": "palghar",
        "vasai": "palghar",
        "vasai east": "palghar",
        "vasai road west": "palghar",
        "vasai west": "palghar",
        "virar": "palghar",
        "virar east": "palghar",
        "virar west": "palghar",
        "thane west": "thane",
        "kolshet": "thane",
        "majiwada": "thane",
        "kandivali east": "mumbai",
        "thane belapur road": "thane",
        "mahim": "mumbai",
        "bhayandar": "thane",
        "bhayandar east": "thane",
        "bhayandar west": "thane",
        "bhayandarpada": "thane",
        "mira bhayandar": "thane",
        "mira bhayandar road": "thane",
        "mira road": "thane",
        "mira road area": "thane",
        "mira road east": "thane",
        "nala sopara": "palghar",
        "naigaon east": "palghar",
        "naigaon west": "palghar",
        "nala sopara east": "palghar",
        "nala sopara west": "palghar",
        "kharghar": "navi mumbai"
    }

    
    # Update city based on location presence
    for key, value in location_mapping.items():
        df.loc[df["location"].str.contains(key, case=False, na=False), "city"] = value

    df['location'] = df['location'].replace('', np.nan)

    #--------------------------------------------------------------------------------------------------------------------------------------------------------------
    
    # property_type : New property, Resale, Rent, Other
    #combine_first Update null elements with value in the same location in other.
    df['property_type'] = df["many_transaction type"].combine_first(df["leftmany_transaction type"])

    # rent / other listings are not used
    df = drop_rows(df, df['property_type'].isin(['other', 'rent']), "property_type is rent/other", dropped_reasons)

    #--------------------------------------------------------------------------------------------------------------------------------------------------------------
    
    # ownership
    df = df.rename(columns={'md_type of ownership': 'ownership'})

    #--------------------------------------------------------------------------------------------------------------------------------------------------------------
    
    #status
    #combine_first Update null elements with value in the same location in other.
    df['status'] = df['many_status'].combine_first(df['leftmany_status'])

    #--------------------------------------------------------------------------------------------------------------------------------------------------------------
    
    #construction
    df = df.rename(columns={'md_age of construction': 'construction'})

    df['construction'] = df['construction'].astype(object).where(df['status'] != 'under construction', 'under construction')
    df['status'] = df['status'].astype(object).where(df['construction'] != 'under construction', 'under construction')

    #--------------------------------------------------------------------------------------------------------------------------------------------------------------
    
    #extra rooms 
    #remove none of these eg:from these 'none of these, store' and keep only store 
    #but if we have only 'none of these' then we keep that as it is 
    #also remove room word from all values 
    df['extra_rooms'] = df['md_additional rooms'].apply(
        lambda x: x if pd.isna(x) or str(x).strip() == 'none of these' else ', '.join(
            [item.replace(' room', '') for item in str(x).split(', ') if item != 'none of these']
        )
    )

    #--------------------------------------------------------------------------------------------------------------------------------------------------------------
    
    #Facing
    #combine_first Update null elements with value in the same location in other.
    df['facing'] = df['leftmany_facing'].combine_first(df['many_facing'])

    #--------------------------------------------------------------------------------------------------------------------------------------------------------------
    
    #towers and available_units
    df = df.rename(columns={'aboutpjt_total units': 'available_units', 
                        'aboutpjt_total towers': 'towers'})

    #--------------------------------------------------------------------------------------------------------------------------------------------------------------
    
    #seller
    df['seller'] = text_col(df, 'potentialaction').str.split(',').str[1].str.split(':').str[2].str.strip(" '\"")

    #--------------------------------------------------------------------------------------------------------------------------------------------------------------
    
    #overlooking
    df['overlooking'] = df['md_overlooking'].apply(
        lambda x: ', '.join(sorted(map(str.strip, x.split(',')))) if isinstance(x, str) else np.nan
    ).astype(object)
    
    # Remove the phrase 'not available' from the 'overlooking' column (missing stays NaN)
    df['overlooking'] = df['overlooking'].str.replace(',? *not available', '', regex=True)

    #--------------------------------------------------------------------------------------------------------------------------------------------------------------
    
    #room_type (apartment listings are not used)
    room_type = df['name'].apply(
        lambda x: 'flat' if 'flat' in str(x) else ('apartment' if 'apartment' in str(x) else 'other')
    )
    df = drop_rows(df, room_type == 'apartment', "room_type is apartment", dropped_reasons)

    #--------------------------------------------------------------------------------------------------------------------------------------------------------------
    
    # adding extra columns
    def add_engineered_features(df):
        """
        Add the 15 ratio / per-unit features (bath_bed_ratio, floor_ratio, area_per_bedroom, ...).
        means eg: area 700, bed 2 -> area_per_bedroom 350; dividing by 0 or a missing value gives NaN, not inf.
        remaining_floors = total_floor - flat_on_floor.
        """
        df = df.copy()
    
        # --- Ratio Features ---
        df["bath_bed_ratio"] = df["bath"].div(df["bed"], fill_value=np.nan).replace([np.inf, -np.inf], np.nan)
        df["bed_area_ratio"] = df["bed"].div(df["area"], fill_value=np.nan).replace([np.inf, -np.inf], np.nan)
        df["bed_bath_ratio"] = df["bed"].div(df["bath"], fill_value=np.nan).replace([np.inf, -np.inf], np.nan)
        df["bed_balcony_ratio"] = df["bed"].div(df["balcony"], fill_value=np.nan).replace([np.inf, -np.inf], np.nan)
    
        # --- Density Features ---
        df["project_density"] = df["available_units"].div(df["project_in_acres"], fill_value=np.nan).replace([np.inf, -np.inf], np.nan)
        df["compactness_ratio"] = df["area"].div(df["project_in_acres"], fill_value=np.nan).replace([np.inf, -np.inf], np.nan)
    
        # --- Floor Features ---
        df["floor_ratio"] = df["flat_on_floor"].div(df["total_floor"], fill_value=np.nan).replace([np.inf, -np.inf], np.nan)
        df["remaining_floors"] = df["total_floor"].sub(df["flat_on_floor"], fill_value=np.nan)
    
        # --- Area per-unit Features ---
        df["area_per_bedroom"] = df["area"].div(df["bed"], fill_value=np.nan).replace([np.inf, -np.inf], np.nan)
        df["area_per_bathroom"] = df["area"].div(df["bath"], fill_value=np.nan).replace([np.inf, -np.inf], np.nan)
        df["area_per_balcony"] = df["area"].div(df["balcony"], fill_value=np.nan).replace([np.inf, -np.inf], np.nan)
        df["area_per_parking"] = df["area"].div(df["parking"], fill_value=np.nan).replace([np.inf, -np.inf], np.nan)
    
        # --- Amenity Ratios ---
        df["balcony_to_bed_ratio"] = df["balcony"].div(df["bed"], fill_value=np.nan).replace([np.inf, -np.inf], np.nan)
        df["parking_to_bed_ratio"] = df["parking"].div(df["bed"], fill_value=np.nan).replace([np.inf, -np.inf], np.nan)
        df["lift_to_total_floor_ratio"] = df["lift"].div(df["total_floor"], fill_value=np.nan).replace([np.inf, -np.inf], np.nan)
    
        return df
    
    
    # numeric inputs of the engineered features (API values can arrive as None)
    for c in ["bed", "bath", "balcony", "parking", "lift", "area", "available_units",
              "project_in_acres", "flat_on_floor", "total_floor"]: 
        df[c] = pd.to_numeric(df[c].replace({None: np.nan}), errors="coerce") if c in df.columns else np.nan # if column is missing, create it with NaN values

    # --- Apply before train-test split ---
    df = add_engineered_features(df)


    #--------------------------------------------------------------------------------------------------------------------------------------------------------------

    # For each property, calculate its distance (km) from the center of its city using the Haversine formula and store it in a new column distance_to_center_km

    # --- City center coordinates ---
    city_centers = {
        'mumbai': (18.9720, 72.8096),
        'navi mumbai': (19.0330, 73.0200),
        'thane': (19.2140, 72.9775),
        'palghar': (19.6967, 72.7699)
    }
    
    # --- Haversine function ---
    def haversine(lat1, lon1, lat2, lon2):
        """Straight-line distance in km between two (lat, lon) points on Earth (Haversine formula)."""
        R = 6371  # km
        lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
        c = 2 * np.arcsin(np.sqrt(a))
        return R * c
    
    # --- Function to add distance column BEFORE split ---
    def add_distance_to_center(df, city_col='city', lat_col='lattitude', lon_col='longitude'):
        """Add distance_to_center_km: how far each property is from the centre of its city (city_centers); NaN for an unknown city."""
        df = df.copy()
        def row_distance(row):
            """Distance (km) from this row's lat/lon to its city centre; NaN if the city is not in city_centers."""
            center = city_centers.get(row[city_col])
            if center is None:  # unknown / missing city -> NaN (imputed later)
                return np.nan
            return haversine(row[lat_col], row[lon_col], center[0], center[1])

        df['distance_to_center_km'] = df.apply(row_distance, axis=1)
        return df
    
    df = add_distance_to_center(df)

    #--------------------------------------------------------------------------------------------------------------------------------------------------------------

    #nearby_location_km

    # Reusable function
    def combine_columns(df, cols, new_col):
        """
        Join several place columns into one text column, in place (missing columns are added as NaN, empty values skipped).
        means eg: 'hospital_1' ... 'hospital_5' -> 'hospital' = 'a(1.2 km), b(3.0 km)'.
        """
        for c in cols:
            if c not in df.columns:
                df[c] = np.nan
        df[new_col] = df[cols].apply(lambda row: ', '.join(filter(pd.notna, row)), axis=1)
    
    # Education
    combine_columns(df, [
        'educational institute_1', 'educational institute_2', 
        'educational institute_3', 'educational institute_4', 
        'educational institute_5'
    ], 'education')
    
    # Transport
    combine_columns(df, [
        'transportation hub_1', 'transportation hub_2', 
        'transportation hub_3', 'transportation hub_4', 
        'transportation hub_5'
    ], 'transport')
    
    # Shopping Centre
    combine_columns(df, [
        'shopping centre_1', 'shopping centre_2', 
        'shopping centre_3', 'shopping centre_4', 
        'shopping centre_5'
    ], 'shopping_centre')
    
    # Commercial Hub
    combine_columns(df, [
        'commercial hub_1', 'commercial hub_2', 
        'commercial hub_3', 'commercial hub_4', 
        'commercial hub_5'
    ], 'commercial_hub')
    
    # Hospital
    combine_columns(df, [
        'hospital_1', 'hospital_2', 
        'hospital_3', 'hospital_4', 
        'hospital_5'
    ], 'hospital')
    
    # Tourist
    combine_columns(df, [
        'tourist spot_1', 'tourist spot_2', 
        'tourist spot_3', 'tourist spot_4'
    ], 'tourist')

    # Function to extract mean km from text
    # Initialize global zero counter
    # Function to extract mean km with zero replacement
    def extract_mean_km(text):
        """
        Average distance in km of all places in the text; 0 km is counted as 0.0001 km.
        means eg: 'a(1.0 km), b(3.0 km)' -> 2.0; NaN or no km values -> NaN.
        """
        if pd.isna(text):
            return np.nan
        km_values = [float(x) for x in re.findall(r'([\d.]+)\s*km', text)]
        km_values = [0.0001 if km == 0.0 else km for km in km_values]  #means something which is in zero km , like hospital in building, make that 0.0001 km
        return sum(km_values) / len(km_values) if km_values else np.nan
    
    # Function to extract min km with zero replacement
    def extract_min_km(text):
        """Smallest distance in km in the text (eg: 'a(1.0 km), b(3.0 km)' -> 1.0); 0 km -> 0.0001; NaN if there is none."""
        if pd.isna(text):
            return np.nan
        km_values = [float(x) for x in re.findall(r'([\d.]+)\s*km', text)]
        km_values = [0.0001 if km == 0.0 else km for km in km_values]  
        return min(km_values) if km_values else np.nan
    
    # Apply to column
    df['education_mean_km'] = df['education'].apply(extract_mean_km)
    df['education_min_km'] = df['education'].apply(extract_min_km)
    
    
    # Function to count places within 2 km
    #so one row has so many values and from that how many are within 2km that we count here
    #eg: [1.0,3.0,1.9,4.8] so here it is 2
    def count_within_2km(text):
        """Number of places within 2 km in the text (eg: 1.0, 3.0, 1.9, 4.8 km -> 2); NaN for NaN."""
        if pd.isna(text):
            return np.nan
        km_values = [float(x) for x in re.findall(r'([\d.]+)\s*km', text)]
        return sum(1 for km in km_values if km <= 2.0)
    
    # List of combined location columns
    location_cols = ['education', 'transport', 'shopping_centre', 'commercial_hub', 'hospital', 'tourist']
    
    # Apply all 3 functions: mean, min, within_2km
    for col in location_cols:
        df[col + '_mean_km'] = df[col].apply(extract_mean_km)
        df[col + '_min_km'] = df[col].apply(extract_min_km)
        df[col + '_within_2km'] = df[col].apply(count_within_2km)
    
    # Show only mean and min columns
    mean_cols = [col + '_mean_km' for col in location_cols]
    min_cols = [col + '_min_km' for col in location_cols]
    within_2km_cols = [col + '_within_2km' for col in location_cols]
    
    # Add final 5 summary columns
    df['overall_min_mean_km'] = df[mean_cols].min(axis=1)
    df['overall_avg_mean_km'] = df[mean_cols].mean(axis=1)
    df['overall_min_min_km'] = df[min_cols].min(axis=1)
    df['overall_avg_min_km'] = df[min_cols].mean(axis=1)
    df['total_within_2km'] = df[within_2km_cols].sum(axis=1) #sum of all within_2km location_cols


    #--------------------------------------------------------------------------------------------------------------------------------------------------------------

    #flooring
    df = df.rename(columns={'md_flooring':'flooring'})

    #--------------------------------------------------------------------------------------------------------------------------------------------------------------

    #amenities
    #this code is for creating separate amenities dataframe
    # Select columns that start with 'am_' and include 'id'
    #am_cols = ['id'] + [col for col in df.columns if col.startswith('am_')]
    
    # Create a separate DataFrame with those columns
    #am_df = df[am_cols].copy()
    
    # Drop 'am_' columns from the original DataFrame (keep 'id')
    #df = df.drop(columns=[col for col in df.columns if col.startswith('am_')])

    am_cols = [col for col in df.columns if col.startswith('am_')]

    # Step 2: Combine values row-wise into a comma-separated string (not a list)
    df['amenities'] = df[am_cols].apply(
        lambda row: ', '.join([str(val).strip() for val in row if isinstance(val, str) and val.strip() != ""]),
        axis=1
    )

    #final
    amenities_weightages = {
        "sea facing": 10,
        "private pool": 10,
        "private jaccuzi": 10,
        "sky villa": 10,
        "helipad": 10,
        "wrap around balcony": 7,
        "infinity swimming pool": 10,
        "high ceiling": 9,
        "located in the heart of city": 10,
        "large open space": 10,
        "skyline view": 10,
        "private terrace/garden": 10,
        "private garage": 10,
        "mansion": 10,
        "club house": 9,
        "large clubhouse": 9,
        "modular kitchen": 9,
        "central ac": 9,
        "banquet hall": 6,
        "premium branded fittings": 9,
        "private garden": 9,
        "full glass wall": 9,
        "garden view": 9,
        "theme based architectures": 9,
        "grand entrance lobby": 9,
        "smart home": 9,
        "library and business centre": 9,
        "recreational pool": 9,
        "projector": 8,
        "swimming pool": 8,
        "gymnasium": 8,
        "indoor squash & badminton courts": 8,
        "outdoor tennis courts": 8,
        "cycling & jogging track": 8,
        "kids play pool with water slides": 8,
        "guest lobby in each floor": 8,
        "aesthetically designed landscape garden": 8,
        "health club with steam / jacuzzi": 8,
        "meditation area": 8,
        "pet park": 8,
        "visitor parking": 8,
        "badminton court": 8,
        "kids play area": 7,
        "community hall": 7,
        "power back up": 7,
        "cctv camera": 7,
        "rain water harvesting": 7,
        "internet/wi-fi connectivity": 7,
        "cycling track": 7,
        "art center": 7,
        "library": 7,
        "fire sprinklers": 7,
        "multipurpose hall": 7,
        "event space & amphitheatre": 7,
        "flower gardens": 6,
        "curated garden": 6,
        "multipurpose courts": 7,
        "dth television facility": 5,
        "fire fighting equipment": 6,
        "provision for power backup": 7,
        "sand pit": 6,
        "sewage treatment plant": 6,
        "solar energy": 7,
        "piped gas": 6,
        "kids club": 6,
        "waste disposal": 6,
        "lift": 5,
        "security": 5,
        "maintenance staff": 5,
        "reserved parking": 5,
        "ro water system": 5,
        "wheelchair accessibility": 5,
        "shopping center": 5,
        "laundry service": 5,
        "bank & atm": 5,
        "community entrance gate": 5,
        "canopy walk": 4,
        "entry exit gate": 4,
        "early learning centre": 4,
        "earth quake resistant": 7,
        "waste water recycling": 6,
        "whiteboard": 3,
        "printer": 3,
        "tea/coffee": 3,
        "house help accommodation": 7,
        "study room": 5,
        "ground water recharging": 5,
        "unknown": 0,
        "3 tier security system": 8,
        "ac in each room": 9,
        "activity deck4": 7,
        "aerobics room": 7,
        "air conditioned": 9,
        "all wooden flooring": 8,
        "arts & craft studio": 6,
        "bar/lounge": 7,
        "barbeque pit": 6,
        "barbeque space": 6,
        "cafeteria/food court": 7,
        "coffee lounge & restaurants": 7,
        "concierge services": 9,
        "conference room": 8,
        "cricket net practice": 6,
        "dance studio": 7,
        "downtown": 10,
        "fingerprint access": 8,
        "fireplace": 6,
        "golf course": 10,
        "hilltop": 10,
        "horticulture": 6,
        "indoor games room": 7,
        "island kitchen layout": 8,
        "jogging and strolling track": 7,
        "kids splash pool": 7,
        "lawn with pathway": 6,
        "guest accommodation":8,
        "marble flooring": 9,
        "mini cinema theatre": 9,
        "half basketball court":7,
        "park": 8,
        "pool with temperature control": 10,
        "intercom facility":6,
        "rentable community space": 6,
        "retail boulevard (retail shops)": 8,
        "service/goods lift": 6,
        "skydeck": 9,
        "vaastu compliant": 7,
        "volleyball court": 6,
        "water front": 10,
        "water storage": 5,
        "water treatment plant": 7,
        "wine cellar": 8
    }

    # --- Function to assign amenities score BEFORE train-test split ---
    def assign_amenities_score(df, column="amenities", weightages=None, output_column="assigned_amenities_score"):
        """
        Add assigned_amenities_score: the sum of the weights of the property's amenities.
        means eg: 'swimming pool, gymnasium' -> 8 + 8 = 16 (weights from amenities_weightages);
        unknown amenities count 0; no amenities or a total of 0 -> NaN.
        """
        if weightages is None:
            weightages = {}

        df = df.copy()

        def calculate_score(amenities_str):
            """Comma-separated amenities -> sum of their weights (rounded to 2); NaN if not text or the total is 0."""
            if not isinstance(amenities_str, str):
                return np.nan  
            amenities_types = [f.strip().lower() for f in amenities_str.split(",")]
            total_weight = sum(weightages.get(f, 0) for f in amenities_types)
            return round(total_weight, 2) if total_weight > 0 else np.nan  

        # Apply calculation
        df[output_column] = df[column].apply(calculate_score)

        return df


    df = assign_amenities_score(df, column="amenities", weightages=amenities_weightages)

    # Count number of amenities by splitting the string on ','
    df['amenities_count'] = df['amenities'].apply(
        lambda x: len(str(x).split(',')) if isinstance(x, str) else 0
    )

    df = df.drop(columns="amenities")

    # Step 3: original 'am_' columns are kept for the recommender (amenities text);
    # select_price_columns drops them for the price model.

    #--------------------------------------------------------------------------------------------------------------------------------------------------------------

    #Custom data corrections and row-level cleaning

    # List of IDs to remove
    ids_to_remove = [
        'cardid70421965',  
        'cardid71698587',
        'cardid41440251',
        'cardid70017925',  
        'cardid73050463',
        'cardid49131617',
        'cardid72273473',
        'cardid66762427',
        'cardid70615879',
        'cardid72819785',
        'cardid71143703',
        'cardid72821117',
        'cardid72884955',
        'cardid72803713',
        'cardid73037481',
        'cardid69783235',
        'cardid73144165',
        'cardid33966233',
        'cardid73046249',
        'cardid69702399',
        'cardid54078457',
        'cardid71697753'
    ]
    
    # Drop rows with matching IDs
    df = drop_rows(df, df['id'].isin(ids_to_remove), "manually removed id", dropped_reasons)
    df = df.reset_index(drop=True)
    
    #after observation 
    ids_to_update = ['cardid73059851', 'cardid72926775', 'cardid58806131']
    
    df.loc[df['id'].isin(ids_to_update), 'city'] = 'palghar'
    df.loc[df['id'].isin(ids_to_update), 'location'] = 'palghar'
    
    #assign 'thane' to the city for all rows where location is 'ulhasnagar'
    df.loc[df['location'] == 'ulhasnagar', 'city'] = 'thane'
    df.loc[df['location'] == 'agashi', 'city'] = 'palghar'
    df.loc[df['location'] == 'bhabola', 'city'] = 'palghar'
    df.loc[df['location'] == 'bolinj', 'city'] = 'palghar'
    df.loc[df['location'] == 'diwanman', 'city'] = 'palghar'
    df.loc[df['location'] == 'dongarpada road', 'city'] = 'palghar'
    df.loc[df['location'] == 'evershine city', 'city'] = 'palghar'
    df.loc[df['location'] == 'juchandra', 'city'] = 'thane'
    df.loc[df['location'] == 'morya nagar', 'city'] = 'palghar'
    df.loc[df['location'] == 'oswal nagari', 'city'] = 'thane'
    df.loc[df['location'] == 'padmavati nagar bolinj', 'city'] = 'palghar'
    df.loc[df['location'] == 'unique garden', 'city'] = 'thane'
    df.loc[df['location'] == 'rustomjee global city', 'city'] = 'palghar'
    df.loc[df['location'] == 'wagholi', 'city'] = 'thane'
    df.loc[df['location'] == 'vinay nagar', 'city'] = 'thane'
    df.loc[df['location'] == 'yashwanth nagar', 'city'] = 'palghar'
    df.loc[df['location'] == 'dongarpada', 'city'] = 'palghar'
    df.loc[df['location'] == 'beverly park', 'city'] = 'thane'
    df.loc[df['location'] == 'padrikhan wadi', 'city'] = 'palghar'
    df.loc[df['location'] == 'medetiya nagar', 'city'] = 'thane'
    df.loc[df['location'] == 'hatkesh udhog nagar', 'city'] = 'thane'
    df.loc[df['location'] == 'kashigaon', 'city'] = 'thane'
    df.loc[df['location'] == 'kashimira', 'city'] = 'thane'
    df.loc[df['location'] == 'sector 8 shanti nagar', 'city'] = 'thane'
    df.loc[df['location'] == 'shanti vihar', 'city'] = 'thane'
    df.loc[df['location'] == 'chulne', 'city'] = 'palghar'
    df.loc[df['location'] == 'mahajan wadi', 'city'] = 'thane'
    df.loc[df['location'] == 'sector 9 shanti nagar', 'city'] = 'thane'
    df.loc[df['location'] == 'chandan shanti', 'city'] = 'thane'
    df.loc[df['location'] == 'pleasant park', 'city'] = 'thane'
    df.loc[df['location'] == 'sector 3 shanti nagar', 'city'] = 'thane'
    df.loc[df['location'] == 'poonam sagar complex', 'city'] = 'thane'
    df.loc[df['location'] == 'stella', 'city'] = 'palghar'
    df.loc[df['location'] == 'ramdev park', 'city'] = 'thane'
    df.loc[df['location'] == 'golden nest phase 1', 'city'] = 'thane'
    df.loc[df['location'] == 'madhuban township', 'city'] = 'palghar'
    
    # Update city to 'thane' where address starts with 'mira' (case insensitive)
    df.loc[df['address'].str.lower().str.startswith('mira', na=False), 'city'] = 'thane'
    
    #make thane in city for all this ids
    ids_to_update = [
        "cardid72703033",
        "cardid69846363",
        "cardid73257889",
        "cardid56191653",
        "cardid72796607",
        "cardid73026297",
        "cardid72794677",
        "cardid66964031",
        "cardid58541153",
        "cardid73076791",
        "cardid72794677",
        "cardid53323155",
        "cardid69812109",
        "cardid69665873",
        "cardid70673145",
        "cardid70120173",
        "cardid60101171",
        "cardid73012265",
        "cardid73028981",
        "cardid71481487",
        "cardid67617413",
        "cardid53977959"
        
    ]
    
    df.loc[df['id'].isin(ids_to_update), 'city'] = 'thane'
    
    #make palghar in city for all this ids
    ids_to_update = [
        "cardid72923721",
        "cardid61647785",
        "cardid70476757",
        "cardid72179863",
        "cardid72846389",
        "cardid73127129",
        "cardid61883771",
        "cardid72998493",
        "cardid73114181",
        "cardid71923233",
        "cardid63887703",
        "cardid72831163"
    ]
    
    df.loc[df['id'].isin(ids_to_update), 'city'] = 'palghar'
    
    #make navi mumbai in city for all this ids
    ids_to_update = [
        "cardid62724753"
    ]
    
    df.loc[df['id'].isin(ids_to_update), 'city'] = 'navi mumbai'


    #--------------------------------------------------------------------------------------------------------------------------------------------------------------



    # Create a mask for rows where 'lattitude' starts with 16, 12, or 9
    mask = (
        df['lattitude'].astype(str).str.startswith('16') |
        df['lattitude'].astype(str).str.startswith('12') |
        df['lattitude'].astype(str).str.startswith('9')
    )
    
    # Replace only 'lattitude' and 'longitude' with NaN for those rows
    df.loc[mask, ['lattitude', 'longitude']] = np.nan

















    
    





    #--------------------------------------------------------------------------------------------------------------------------------------------------------------

    # Full shared table (price model AND recommender). select_price_columns()
    # keeps only the price model's columns.
    logger.info(f"basic_cleaning done | shape: {df.shape}")
    df.attrs["dropped_reasons"] = dropped_reasons
    return df


def select_price_columns(data: pd.DataFrame) -> pd.DataFrame:
    """Price model: drop helper, text and id columns, plus the recommender-only columns."""
    df = data.copy()
    am_cols = [col for col in df.columns if col.startswith('am_')]

    #drop columns
    df = df.drop(['bhk_type', 'ap_pjt_url'] + am_cols, axis=1, errors="ignore")  # recommender-only
    df = df.drop(['numberofrooms','bb_beds','leftbb_beds','bb_bed','leftbb_bed','multi_bed_filled','bb_baths','leftbb_baths','bb_bath','leftbb_bath','multi_bath_filled',
             'bb_covered-parking','leftbb_covered-parking','many_car parking','leftmany_car parking','md_price breakup','property_loc','many_transaction type',
             'leftmany_transaction type','many_type of ownership','leftmany_type of ownership','many_status', 'leftmany_status','many_lifts','md_lift','leftmany_lifts',
             'many_lift','leftmany_lift','multi_lift_filled','aboutpjt_total floors','floor_work_1','many_floor','leftmany_floor','md_floors allowed for construction',
             'construction_1','many_age of construction','leftmany_age of construction','bb_balcony', 'leftbb_balcony', 'bb_balconies','leftbb_balconies',
             'leftmany_additional rooms', 'balcony1', 'many_additional rooms','extra_room', 'md_additional rooms','leftmany_facing','many_facing','ap_unit','ap_tower',
             'ap_tower & unit','geo','potentialaction','md_overlooking','room_type','aboutpjt_project size','educational institute_1','educational institute_2',
             'educational institute_3','educational institute_4','educational institute_5','transportation hub_1','transportation hub_2','transportation hub_3',
             'transportation hub_4','transportation hub_5','shopping centre_1','shopping centre_2','shopping centre_3','shopping centre_4','shopping centre_5',
             'commercial hub_1','commercial hub_2','commercial hub_3','commercial hub_4','commercial hub_5','hospital_1','hospital_2','hospital_3','hospital_4','hospital_5',
             'tourist spot_1','tourist spot_2','tourist spot_3','tourist spot_4','education', 'transport', 'shopping_centre', 'commercial_hub', 'hospital', 'tourist',
             'url','image','image_urls','name','wholeaddress','address','powercut_hours','id','price_category','costpersqft','emi', 'authority_approval_clean','rera_id_grouped',
             'nearby_landmarks'
            ],axis=1,errors="ignore") # 'locality_rank', 'locality_url_rating'
    logger.info(f"select_price_columns done | shape: {df.shape}")
    return df

def property_missingness_identification(data: pd.DataFrame) -> pd.DataFrame:
    """Drop the tourist / hospital mean and min km columns (more than 70% missing)."""
    logger.info("Handling missingness")
    df = data.copy()
    #drop more than 70% missing value columns 
    cols_to_drop = ['tourist_mean_km', 'tourist_min_km', 'hospital_mean_km', 'hospital_min_km']
    df = df.drop(columns=cols_to_drop, errors="ignore")
    return df


def perform_property_data_cleaning(data: pd.DataFrame, training: bool = False) -> pd.DataFrame:
    """
    Clean raw MagicBricks data into model features.

    training=True  -> DVC pipeline: price is parsed and kept (target).
    training=False -> API (app.py): no price column.
    Invalid rows are dropped in both modes. In prediction mode, if every input
    row is dropped, InvalidPropertyError is raised with the reason(s).
    """
    logger.info(f"Starting full property data cleaning pipeline | training={training}")
    full = basic_cleaning(data, training=training)
    dropped_reasons = full.attrs.get("dropped_reasons", [])
    basic = select_price_columns(full)
    cleaned_data = property_missingness_identification(basic)
    if not training and cleaned_data.empty:
        reasons = ", ".join(dropped_reasons) or "invalid input"
        raise InvalidPropertyError(f"Property not supported by the model: {reasons}")
    return cleaned_data


if __name__ == "__main__":
    # root path
    root_path = Path(__file__).parent.parent.parent

    # data save directory
    cleaned_data_save_dir = root_path / "data" / "cleaned"
    cleaned_data_save_dir.mkdir(parents=True, exist_ok=True)

    # data save path
    cleaned_data_save_path = cleaned_data_save_dir / "property_cleaned.csv"

    # data load path
    data_load_path = (
        root_path / "data" / "raw" / "f_original magicbricks cleaned 12022 data.csv"
    )

    # load the data
    df = load_data(data_load_path)

    # clean the data (training mode) and save
    cleaned_df = perform_property_data_cleaning(df, training=True)
    cleaned_df.to_csv(cleaned_data_save_path, index=False)
    logger.info(f"Data cleaned and saved to {cleaned_data_save_path} | shape: {cleaned_df.shape}")
