import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Customer Segmentation", page_icon="🛍️", layout="wide")


@st.cache_resource
def load_bundle():
    return joblib.load("model/segmentation_model.joblib")


@st.cache_data
def load_profile():
    return pd.read_csv("outputs/segment_profile.csv", index_col=0)


def predict_segments(bundle, df):
    X = np.log1p(df[["Recency", "Frequency", "Monetary"]].astype(float).clip(lower=0)).values
    labels = bundle["kmeans"].predict(bundle["scaler"].transform(X))
    return [bundle["segment_names"][int(c)] for c in labels]


bundle = load_bundle()
profile = load_profile()

st.title("🛍️ Customer Segmentation (RFM + K-Means)")
st.write(
    "Groups online-retail customers by **Recency** (days since last order), "
    "**Frequency** (number of orders) and **Monetary** (total spend), "
    "so marketing can treat each group differently."
)

tab1, tab2, tab3 = st.tabs(["Predict one customer", "Upload a CSV", "Segment overview"])

with tab1:
    c1, c2, c3 = st.columns(3)
    r = c1.number_input("Recency (days since last order)", min_value=0, value=30, step=1)
    f = c2.number_input("Frequency (number of orders)", min_value=1, value=5, step=1)
    m = c3.number_input("Monetary (total spend)", min_value=0.0, value=500.0, step=50.0)
    if st.button("Find segment"):
        seg = predict_segments(
            bundle, pd.DataFrame({"Recency": [r], "Frequency": [f], "Monetary": [m]})
        )[0]
        st.success(f"Segment: **{seg}**")
        st.info(bundle["actions"].get(seg, "Review this segment manually."))

with tab2:
    st.write("Upload a CSV with columns: `Recency`, `Frequency`, `Monetary`.")
    up = st.file_uploader("CSV file", type="csv")
    if up is not None:
        data = pd.read_csv(up)
        missing = [c for c in ["Recency", "Frequency", "Monetary"] if c not in data.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            data["Segment"] = predict_segments(bundle, data)
            st.dataframe(data)
            st.download_button(
                "Download results", data.to_csv(index=False), "segmented_customers.csv"
            )

with tab3:
    st.subheader("Segment profile")
    st.dataframe(profile)
    col1, col2 = st.columns(2)
    col1.image("outputs/pca_scatter.png", caption="Segments (PCA view)")
    col2.image("outputs/segment_share.png", caption="Customers vs revenue share")
    st.image("outputs/segment_boxplots.png", caption="RFM by segment")
