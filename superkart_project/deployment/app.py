import os
import streamlit as st
import pandas as pd
import joblib

# ---------------------------------------------------------------
# Load the model committed by the GitHub Actions pipeline
# (it sits next to this file in superkart_project/deployment/)
# ---------------------------------------------------------------
MODEL_PATH = os.path.join(os.path.dirname(__file__), "best_superkart_sales_model_v1.joblib")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

# Columns the model was trained on (Product_Id and Store_Id were dropped in prep.py)
FEATURES = [
    "Product_Weight", "Product_Sugar_Content", "Product_Allocated_Area",
    "Product_Type", "Product_MRP", "Store_Establishment_Year",
    "Store_Size", "Store_Location_City_Type", "Store_Type",
]

# Profiles of the four existing SuperKart stores (taken from the training data)
STORES = {
    "OUT001": {"Store_Establishment_Year": 1987, "Store_Size": "High",
               "Store_Location_City_Type": "Tier 2", "Store_Type": "Supermarket Type1"},
    "OUT002": {"Store_Establishment_Year": 1998, "Store_Size": "Small",
               "Store_Location_City_Type": "Tier 3", "Store_Type": "Food Mart"},
    "OUT003": {"Store_Establishment_Year": 1999, "Store_Size": "Medium",
               "Store_Location_City_Type": "Tier 1", "Store_Type": "Departmental Store"},
    "OUT004": {"Store_Establishment_Year": 2009, "Store_Size": "Medium",
               "Store_Location_City_Type": "Tier 2", "Store_Type": "Supermarket Type2"},
}

PRODUCT_TYPES = [
    "Fruits and Vegetables", "Snack Foods", "Frozen Foods", "Dairy", "Household",
    "Baking Goods", "Canned", "Health and Hygiene", "Meat", "Soft Drinks", "Breads",
    "Hard Drinks", "Others", "Starchy Foods", "Breakfast", "Seafood",
]

# ---------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------
st.set_page_config(page_title="SuperKart Sales Forecast", page_icon="🛒")
st.title("SuperKart Sales Forecast")
st.write("""
This application forecasts the **total sales revenue** a product will generate in a
SuperKart store, based on product attributes and store characteristics.
Use it to plan store-level sales, procurement, and shelf-space allocation.
""")

tab_single, tab_batch = st.tabs(["Single prediction", "Batch forecast (CSV)"])

# ---------------- Single prediction ----------------
with tab_single:
    st.subheader("Product details")
    col1, col2 = st.columns(2)
    with col1:
        product_type = st.selectbox("Product Type", PRODUCT_TYPES)
        sugar_content = st.selectbox("Sugar Content", ["Low Sugar", "Regular", "No Sugar"])
        product_weight = st.number_input("Product Weight", min_value=1.0, max_value=30.0,
                                         value=12.65, step=0.01)
    with col2:
        product_mrp = st.number_input("Product MRP", min_value=1.0, max_value=500.0,
                                      value=147.0, step=0.5)
        allocated_area = st.number_input("Allocated Display Area (ratio)", min_value=0.0,
                                         max_value=1.0, value=0.069, step=0.001, format="%.3f")

    st.subheader("Store details")
    store_choice = st.selectbox("Store", list(STORES.keys()) + ["New / other store"])
    if store_choice in STORES:
        store = STORES[store_choice]
        st.caption(f"{store['Store_Type']} · {store['Store_Size']} size · "
                   f"{store['Store_Location_City_Type']} · established {store['Store_Establishment_Year']}")
    else:
        c1, c2 = st.columns(2)
        with c1:
            store_type = st.selectbox("Store Type", ["Supermarket Type1", "Supermarket Type2",
                                                     "Departmental Store", "Food Mart"])
            store_size = st.selectbox("Store Size", ["Small", "Medium", "High"])
        with c2:
            city_type = st.selectbox("City Type", ["Tier 1", "Tier 2", "Tier 3"])
            est_year = st.number_input("Establishment Year", min_value=1950, max_value=2026,
                                       value=2005, step=1)
        store = {"Store_Establishment_Year": int(est_year), "Store_Size": store_size,
                 "Store_Location_City_Type": city_type, "Store_Type": store_type}

    # Assemble the inputs into a single-row DataFrame
    input_data = pd.DataFrame([{
        "Product_Weight": product_weight,
        "Product_Sugar_Content": sugar_content,
        "Product_Allocated_Area": allocated_area,
        "Product_Type": product_type,
        "Product_MRP": product_mrp,
        **store,
    }])[FEATURES]

    with st.expander("Input sent to the model"):
        st.dataframe(input_data, hide_index=True)

    if st.button("Predict Sales", type="primary"):
        prediction = float(model.predict(input_data)[0])
        st.subheader("Prediction Result:")
        st.success(f"Forecast Product-Store Sales Total: **{prediction:,.2f}**")

# ---------------- Batch forecast ----------------
with tab_batch:
    st.write("Upload a CSV with the same columns as the SuperKart dataset "
             "(Product_Id and Store_Id are optional) to forecast many rows at once.")
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is not None:
        batch = pd.read_csv(uploaded)
        missing = [c for c in FEATURES if c not in batch.columns]
        if missing:
            st.error(f"The file is missing these columns: {missing}")
        else:
            # Apply the same cleaning as prep.py
            batch["Product_Sugar_Content"] = batch["Product_Sugar_Content"].replace({"reg": "Regular"})
            batch["Predicted_Sales"] = model.predict(batch[FEATURES]).round(2)
            st.metric("Total forecast revenue", f"{batch['Predicted_Sales'].sum():,.0f}")
            group_col = "Store_Id" if "Store_Id" in batch.columns else "Store_Type"
            st.write(f"Forecast revenue by {group_col}")
            st.bar_chart(batch.groupby(group_col)["Predicted_Sales"].sum())
            st.dataframe(batch, hide_index=True)
            st.download_button("Download predictions", batch.to_csv(index=False),
                               file_name="superkart_predictions.csv", mime="text/csv")
