"""Customer Segmentation with RFM + K-Means (Online Retail II dataset).

Run:
    python segmentation.py --data data/online_retail_II.csv
    python segmentation.py --data data/online_retail_II.xlsx --k 4

Outputs:
    outputs/   -> plots and CSV tables
    model/     -> segmentation_model.joblib (used by app.py)
"""
import argparse
import os

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
FEATURES = ["Recency", "Frequency", "Monetary"]

# Segment names are given from worst to best (lowest to highest RFM score).
# ALWAYS check them against the profile table and rename if they do not fit.
NAMES_BY_K = {
    3: ["Lost / Inactive", "Potential", "Champions"],
    4: ["Lost / Inactive", "At Risk", "New / Recent", "Champions"],
    5: ["Lost / Inactive", "At Risk", "Potential", "New / Recent", "Champions"],
    6: ["Lost / Inactive", "At Risk", "Low Value", "Potential", "New / Recent", "Champions"],
}

ACTIONS = {
    "Champions": "Reward them: loyalty perks, early access, ask for reviews and referrals.",
    "New / Recent": "Welcome them and encourage a 2nd and 3rd purchase with a small offer.",
    "Potential": "Nudge toward more frequent purchases with offers and reminders.",
    "At Risk": "Run a win-back campaign with a personal offer before they are gone.",
    "Low Value": "Use low-cost automated emails. Do not spend much here.",
    "Lost / Inactive": "Send a cheap reactivation email. Accept that many will not return.",
}


# ---------------------------------------------------------------- 1. Load
def load_data(path):
    if path.lower().endswith((".xlsx", ".xls")):
        sheets = pd.read_excel(path, sheet_name=None)  # Online Retail II has 2 sheets
        df = pd.concat(sheets.values(), ignore_index=True)
    else:
        df = pd.read_csv(path, encoding="latin-1")
    df = df.rename(
        columns={"Customer ID": "CustomerID", "InvoiceNo": "Invoice", "UnitPrice": "Price"}
    )
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    print(f"Loaded {len(df):,} rows, columns: {list(df.columns)}")
    return df


# ---------------------------------------------------------------- 2. Clean
def clean_data(df):
    n0 = len(df)
    df = df.dropna(subset=["CustomerID"])  # cannot segment unknown customers
    df = df[~df["Invoice"].astype(str).str.startswith("C")]  # cancelled orders
    df = df[(df["Quantity"] > 0) & (df["Price"] > 0)]  # returns / bad prices
    df = df.drop_duplicates().copy()
    df["CustomerID"] = df["CustomerID"].astype(int)
    df["Revenue"] = df["Quantity"] * df["Price"]
    print(f"Cleaned: {n0:,} -> {len(df):,} rows, {df['CustomerID'].nunique():,} customers")
    return df


# ---------------------------------------------------------------- 3. RFM
def build_rfm(df):
    snapshot = df["InvoiceDate"].max() + pd.Timedelta(days=1)
    rfm = df.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda x: (snapshot - x.max()).days),
        Frequency=("Invoice", "nunique"),
        Monetary=("Revenue", "sum"),
    )
    print("\nRFM summary:\n", rfm.describe().round(1))
    return rfm


# ---------------------------------------------------------------- 4. Transform
def transform(rfm, out_dir):
    print("\nSkewness before log:\n", rfm[FEATURES].skew().round(2))
    rfm_log = np.log1p(rfm[FEATURES])
    print("Skewness after log:\n", rfm_log.skew().round(2))

    fig, axes = plt.subplots(2, 3, figsize=(13, 6))
    for i, col in enumerate(FEATURES):
        sns.histplot(rfm[col], bins=40, ax=axes[0, i]).set_title(f"{col} (raw)")
        sns.histplot(rfm_log[col], bins=40, ax=axes[1, i]).set_title(f"{col} (log)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "rfm_distributions.png"), dpi=130)
    plt.close()

    scaler = StandardScaler()
    X = scaler.fit_transform(rfm_log.values)
    return X, scaler


# ---------------------------------------------------------------- 5. Choose k
def evaluate_k(X, out_dir, k_min=2, k_max=10):
    rows = []
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
        rows.append(
            {
                "k": k,
                "inertia": km.inertia_,
                "silhouette": silhouette_score(X, km.labels_),
                "davies_bouldin": davies_bouldin_score(X, km.labels_),
            }
        )
    res = pd.DataFrame(rows)
    print("\nChoosing k:\n", res.round(3).to_string(index=False))
    res.to_csv(os.path.join(out_dir, "k_evaluation.csv"), index=False)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].plot(res["k"], res["inertia"], marker="o")
    axes[0].set_title("Elbow (inertia, lower is better)")
    axes[1].plot(res["k"], res["silhouette"], marker="o", color="green")
    axes[1].set_title("Silhouette (higher is better)")
    axes[2].plot(res["k"], res["davies_bouldin"], marker="o", color="red")
    axes[2].set_title("Davies-Bouldin (lower is better)")
    for ax in axes:
        ax.set_xlabel("k")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "choose_k.png"), dpi=130)
    plt.close()
    return res


def auto_pick_k(res):
    # k=2 usually scores best but is too coarse for marketing, so look at 3 to 6.
    sub = res[(res["k"] >= 3) & (res["k"] <= 6)]
    return int(sub.loc[sub["silhouette"].idxmax(), "k"])


# ---------------------------------------------------------------- 6. Fit + compare
def name_segments(km, k):
    c = km.cluster_centers_  # columns: Recency, Frequency, Monetary (scaled)
    score = -c[:, 0] + c[:, 1] + c[:, 2]  # low recency is good; high F and M are good
    order = np.argsort(score)  # worst -> best
    names = NAMES_BY_K.get(k, [f"Segment {i + 1}" for i in range(k)])
    return {int(cl): names[rank] for rank, cl in enumerate(order)}


def compare_with_hierarchical(X, km_labels, k, out_dir):
    hc_labels = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
    comp = pd.DataFrame(
        {
            "Method": ["K-Means", "Hierarchical (Ward)"],
            "Silhouette": [silhouette_score(X, km_labels), silhouette_score(X, hc_labels)],
            "Davies-Bouldin": [
                davies_bouldin_score(X, km_labels),
                davies_bouldin_score(X, hc_labels),
            ],
        }
    ).round(3)
    ari = adjusted_rand_score(km_labels, hc_labels)
    print("\nMethod comparison:\n", comp.to_string(index=False))
    print(f"Agreement between the two methods (adjusted Rand index): {ari:.2f}")
    comp.to_csv(os.path.join(out_dir, "method_comparison.csv"), index=False)


# ---------------------------------------------------------------- 7. Profile + plots
def profile_segments(rfm, out_dir):
    prof = rfm.groupby("Segment").agg(
        Customers=("Recency", "size"),
        Avg_Recency_days=("Recency", "mean"),
        Avg_Frequency_orders=("Frequency", "mean"),
        Avg_Monetary=("Monetary", "mean"),
        Total_Revenue=("Monetary", "sum"),
    )
    prof["Pct_Customers"] = 100 * prof["Customers"] / prof["Customers"].sum()
    prof["Pct_Revenue"] = 100 * prof["Total_Revenue"] / prof["Total_Revenue"].sum()
    prof = prof.sort_values("Total_Revenue", ascending=False).round(1)
    prof["Suggested_Action"] = [ACTIONS.get(s, "Review this segment manually.") for s in prof.index]
    print("\nSegment profile:\n", prof.drop(columns="Suggested_Action").to_string())
    prof.to_csv(os.path.join(out_dir, "segment_profile.csv"))
    return prof


def make_plots(rfm, X, out_dir):
    order = list(rfm.groupby("Segment")["Monetary"].sum().sort_values(ascending=False).index)

    # PCA scatter
    pcs = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(X)
    plt.figure(figsize=(8, 6))
    sns.scatterplot(
        x=pcs[:, 0], y=pcs[:, 1], hue=rfm["Segment"].values, hue_order=order, s=12, alpha=0.7
    )
    plt.title("Customer segments (PCA view of RFM)")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "pca_scatter.png"), dpi=130)
    plt.close()

    # Boxplots
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, col in zip(axes, FEATURES):
        sns.boxplot(data=rfm, x="Segment", y=col, order=order, ax=ax)
        ax.set_yscale("log")
        ax.set_title(f"{col} by segment (log scale)")
        ax.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "segment_boxplots.png"), dpi=130)
    plt.close()

    # Customers vs revenue share
    share = pd.DataFrame(
        {
            "% of customers": rfm["Segment"].value_counts(normalize=True) * 100,
            "% of revenue": rfm.groupby("Segment")["Monetary"].sum() / rfm["Monetary"].sum() * 100,
        }
    ).loc[order]
    share.plot(kind="bar", figsize=(9, 5))
    plt.title("Share of customers vs share of revenue")
    plt.ylabel("%")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "segment_share.png"), dpi=130)
    plt.close()


# ---------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="path to online_retail_II .csv or .xlsx")
    parser.add_argument("--k", type=int, default=None, help="number of clusters (default: auto)")
    parser.add_argument("--out", default="outputs")
    parser.add_argument("--model-dir", default="model")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.model_dir, exist_ok=True)

    df = clean_data(load_data(args.data))
    rfm = build_rfm(df)
    X, scaler = transform(rfm, args.out)

    res = evaluate_k(X, args.out)
    k = args.k or auto_pick_k(res)
    print(f"\nUsing k = {k}")

    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
    names = name_segments(km, k)
    rfm["Segment"] = [names[int(c)] for c in km.labels_]

    compare_with_hierarchical(X, km.labels_, k, args.out)
    profile_segments(rfm, args.out)
    make_plots(rfm, X, args.out)

    rfm.to_csv(os.path.join(args.out, "customers_segmented.csv"))
    joblib.dump(
        {
            "scaler": scaler,
            "kmeans": km,
            "segment_names": names,
            "actions": ACTIONS,
            "features": FEATURES,
            "k": k,
        },
        os.path.join(args.model_dir, "segmentation_model.joblib"),
    )
    print(f"\nDone. See '{args.out}/' and '{args.model_dir}/'.")


if __name__ == "__main__":
    main()
