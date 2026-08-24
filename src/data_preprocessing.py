from pathlib import Path

import pandas as pd


DATA_PATH = Path("data/raw/telco_churn.xlsx")
PROCESSED_PATH = Path("data/processed/churn_cleaned.csv")


DROP_COLUMNS = [
    "CustomerID",
    "Count",
    "Country",
    "State",
    "City",
    "Zip Code",
    "Lat Long",
    "Latitude",
    "Longitude",
    "Churn Value",
    "Churn Score",
    "Churn Reason",
]


def load_data(path: Path) -> pd.DataFrame:
    """Load the Telco churn dataset."""
    return pd.read_excel(path, engine="openpyxl")


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw churn dataset."""

    data = df.copy()

    # Convert Total Charges to numeric.
    data["Total Charges"] = pd.to_numeric(
        data["Total Charges"],
        errors="coerce",
    )

    # Convert target to binary.
    data["Churn Label"] = data["Churn Label"].map(
        {"No": 0, "Yes": 1}
    )

    # Remove leakage, identifiers, and unnecessary columns.
    data = data.drop(columns=DROP_COLUMNS)

    # Remove rows with missing values created during numeric conversion.
    data = data.dropna()

    return data


if __name__ == "__main__":
    df = load_data(DATA_PATH)

    print("Raw dataset shape:", df.shape)

    cleaned_df = clean_data(df)

    print("Cleaned dataset shape:", cleaned_df.shape)

    print("\nCleaned columns:")
    print(cleaned_df.columns.tolist())

    print("\nMissing values:")
    print(cleaned_df.isnull().sum())

    print("\nTarget distribution:")
    print(cleaned_df["Churn Label"].value_counts())

    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(PROCESSED_PATH, index=False)

    print(f"\nSaved cleaned dataset to: {PROCESSED_PATH}")