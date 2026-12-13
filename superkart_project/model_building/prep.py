# for data manipulation
import pandas as pd
# for splitting the data into train and test sets
from sklearn.model_selection import train_test_split

DATASET_PATH = "superkart_project/data/SuperKart.csv"

# Load the dataset directly from the repository data folder
df = pd.read_csv(DATASET_PATH)
print("Dataset loaded successfully. Shape:", df.shape)

# ---------------- Data cleaning ----------------
# 1. 'reg' is an inconsistent label for 'Regular' in the sugar content column
df["Product_Sugar_Content"] = df["Product_Sugar_Content"].replace({"reg": "Regular"})

# 2. Drop exact duplicate rows (if any) and rows with a missing target
df = df.drop_duplicates()
df = df.dropna(subset=["Product_Store_Sales_Total"])

# 3. Remove columns that carry no predictive information:
#    - Product_Id is unique for every row (a pure identifier)
#    - Store_Id is a label whose information is already captured by
#      Store_Type, Store_Size, Store_Location_City_Type and Store_Establishment_Year
df = df.drop(columns=["Product_Id", "Store_Id"])

# NOTE: categorical columns are intentionally kept as raw strings.
# They are one-hot encoded inside the training pipeline, and the Streamlit app
# sends the same raw strings, so training and serving stay consistent.

# Define target variable
target_col = "Product_Store_Sales_Total"

# Split into X (features) and y (target)
X = df.drop(columns=[target_col])
y = df[target_col]

# Perform train-test split (80/20)
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Save the splits locally; the workflow uploads them as an artifact for the next job
Xtrain.to_csv("Xtrain.csv", index=False)
Xtest.to_csv("Xtest.csv", index=False)
ytrain.to_csv("ytrain.csv", index=False)
ytest.to_csv("ytest.csv", index=False)

print("Sugar content categories after cleaning:", sorted(X["Product_Sugar_Content"].unique()))
print(f"Data prepared: train={Xtrain.shape}, test={Xtest.shape}. Splits written.")
