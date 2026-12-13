# ===============================
# data_preparation.py
# ===============================

# This script prepares the cleaned dataset for model training.

# 1. Loads the cleaned property dataset from data/cleaned.
# 2. Reads test_size and random_state from params.yaml.
# 3. Splits the dataset into training and testing datasets using train_test_split.
# 4. Creates the data/interim directory if it does not exist.
# 5. Saves the training and testing datasets as train.csv and test.csv.
# 6. Logs the data loading, splitting and saving operations.
# ===============================

import pandas as pd
from sklearn.model_selection import train_test_split
import yaml
import logging
from pathlib import Path


# =====================================================
# LOGGER SETUP
# =====================================================
# sets up a logger so the data_preparation script can print informative messages while it runs
logger = logging.getLogger("data_preparation") 
logger.setLevel(logging.INFO)

# console handler
handler = logging.StreamHandler()
handler.setLevel(logging.INFO)

# create a fomratter
formatter = logging.Formatter(fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
# add formatter to handler
handler.setFormatter(formatter)

if not logger.handlers:
    logger.addHandler(handler)


# =====================================================
# FUNCTIONS
# =====================================================
def load_data(data_path: Path) -> pd.DataFrame:
    """Load the cleaned dataset from the specified path."""
    try:
        df = pd.read_csv(data_path)
        logger.info(f"Data loaded from {data_path} | Shape: {df.shape}")
        return df
    except FileNotFoundError:
        logger.error("The file to load does not exist")
        raise


def split_data(data: pd.DataFrame, test_size: float, random_state: int):
    """Split the dataset into training and testing datasets."""
    train_data, test_data = train_test_split(
        data,
        test_size=test_size,
        random_state=random_state
    )
    return train_data, test_data


def read_params(file_path: Path) -> dict:
    """Read parameters from a YAML file and return them as a dictionary."""
    with open(file_path, "r") as f:
        return yaml.safe_load(f)


def save_data(data: pd.DataFrame, save_path: Path) -> None:
    """Save the DataFrame to a CSV file at the specified path."""
    data.to_csv(save_path, index=False)


# =====================================================
# MAIN
# =====================================================
if __name__ == "__main__":

    # root path
    root_path = Path(__file__).parent.parent.parent
    #__file__ path of the current file.

    # ---------------- Paths ----------------
    data_path = root_path / "data" / "cleaned" / "property_cleaned.csv"

    save_data_dir = root_path / "data" / "interim"
    save_data_dir.mkdir(parents=True, exist_ok=True) #makes sure the output folder data\interim exists
    #this line always for the code above it

    save_train_path = save_data_dir / "train.csv"
    save_test_path = save_data_dir / "test.csv"

    params_file_path = root_path / "params.yaml"

    # ---------------- Load data ----------------
    df = load_data(data_path)

    # ---------------- Read params ----------------
    params = read_params(params_file_path)["Data_Preparation"]
    test_size = params["test_size"]
    random_state = params["random_state"]

    logger.info("Parameters read successfully")

    # ---------------- Split data ----------------
    train_data, test_data = split_data(
        df,
        test_size=test_size,
        random_state=random_state
    )

    logger.info(
        f"Dataset split | Train: {train_data.shape}, Test: {test_data.shape}"
    )

    # ---------------- Save data ----------------
    save_data(train_data, save_train_path)
    logger.info("Train data saved")

    save_data(test_data, save_test_path)
    logger.info("Test data saved")
