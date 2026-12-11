# Customer Segmentation with RFM and K-Means

Groups online-retail customers into four segments (Champions, At Risk, New / Recent, Lost / Inactive) so a business can treat each group differently.

**Live app:**   https://customer-segmentation-bbxdw2nvvkhcpditsrze3d.streamlit.app/

## Problem
Sending the same offer to every customer wastes money. This project groups customers by buying behaviour and suggests an action for each group.

## Data
[Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) (UCI): transactions from a UK online retailer, 2009 to 2011.
- 1,067,371 rows before cleaning
- 779,425 rows and **5,878 customers** after cleaning

## Method
1. Cleaned the data: removed rows with no customer ID, cancelled invoices, negative quantities and zero prices, and dropped duplicates.
2. Built RFM features per customer:
   - **Recency:** days since the last purchase
   - **Frequency:** number of orders
   - **Monetary:** total spend
3. Frequency and Monetary were very right-skewed (skewness 12.6 and 25.1), so I applied a log transform and then standardised all three features.
4. Chose the number of clusters using the elbow method, silhouette score and Davies-Bouldin score for k = 2 to 10.
5. Fitted K-Means and compared it with hierarchical (Ward) clustering.
6. Named each segment from its average RFM values and wrote a suggested action for it.

## Results
I chose **k = 4**. K = 2 had the highest silhouette score (0.439), but two groups is too coarse for marketing, so I looked at k = 3 to 6. Of those, k = 4 had the best silhouette score (0.365).

| Segment | Customers | % of customers | % of revenue | Avg recency (days) | Avg orders | Avg spend |
|---|---|---|---|---|---|---|
| Champions | 1,196 | 20.3% | 73.9% | 27.7 | 19.3 | 10,731 |
| At Risk | 1,459 | 24.8% | 16.4% | 230.1 | 5.1 | 1,949 |
| New / Recent | 1,250 | 21.3% | 6.2% | 28.3 | 3.1 | 858 |
| Lost / Inactive | 1,973 | 33.6% | 3.6% | 394.9 | 1.4 | 317 |

**Key findings**
- Champions are only about 20% of customers but bring about 74% of revenue.
- At Risk customers spent well in the past but have not bought for about 230 days, so they are the best group for a win-back offer.
- New / Recent customers bought recently but only about 3 times, so the goal is a second and third purchase.
- Lost / Inactive customers are 34% of customers but only 4% of revenue, so only low-cost reactivation makes sense.

**Model comparison**

| Method | Silhouette | Davies-Bouldin |
|---|---|---|
| K-Means | 0.365 | 0.930 |
| Hierarchical (Ward) | 0.257 | 1.166 |

K-Means gave clearer groups, so I kept it. The two methods agree only moderately (adjusted Rand index 0.45).

![Segments](outputs/pca_scatter.png)
![Share](outputs/segment_share.png)

## Limitations
- The silhouette score of 0.365 is moderate. Customer behaviour is a continuous spectrum, so the segment edges are not sharp.
- Clusters have no single right answer. I chose k using the scores and business usefulness together.
- RFM uses only purchase behaviour, not product type, profit margin or customer demographics.
- Data is from one UK retailer, so results may not apply elsewhere.
- Segments are a snapshot and should be re-run regularly.

## Run it yourself
```bash
pip install -r requirements.txt
python segmentation.py --data data/online_retail_II.xlsx
python -m streamlit run app.py
```

## Project structure
```
segmentation.py   # full pipeline: clean, RFM, cluster, plots, save model
app.py            # Streamlit app
model/            # saved scaler + K-Means model
outputs/          # plots and tables
requirements.txt
```

## Tools
Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Streamlit.
