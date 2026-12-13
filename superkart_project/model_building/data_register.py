# for data manipulation
import pandas as pd

RAW_PATH = "superkart_project/data/SuperKart.csv"

# Load the raw dataset straight from the repository data folder
df = pd.read_csv(RAW_PATH)

# Validate that every expected column is present before treating the data as "registered"
expected_columns = [
    "Product_Id", "Product_Weight", "Product_Sugar_Content", "Product_Allocated_Area",
    "Product_Type", "Product_MRP", "Store_Id", "Store_Establishment_Year",
    "Store_Size", "Store_Location_City_Type", "Store_Type", "Product_Store_Sales_Total",
]
missing = [c for c in expected_columns if c not in df.columns]
if missing:
    raise ValueError(f"Dataset is missing expected columns: {missing}")

# Basic sanity checks: the target must be numeric and non-empty
if df.empty:
    raise ValueError("Dataset is empty.")
if not pd.api.types.is_numeric_dtype(df["Product_Store_Sales_Total"]):
    raise TypeError("Target column Product_Store_Sales_Total must be numeric.")

print("Dataset registered successfully.")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
print("Columns:", list(df.columns))
print(f"Missing values in total: {int(df.isnull().sum().sum())}")
print(f"Duplicate rows: {int(df.duplicated().sum())}")
print("Target column summary (Product_Store_Sales_Total):")
print(df["Product_Store_Sales_Total"].describe().round(2))
