import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler,  MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import seaborn as sns

# A) Read + Cleaning
excel_path = "Βιβλίο1.xlsx"

# Check file existence BEFORE reading
if not os.path.exists(excel_path):
    raise FileNotFoundError(f"Το αρχείο {excel_path} δεν βρέθηκε")
df = pd.read_excel(excel_path)

# Clean headers
df.columns = df.columns.astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
required = ["Payer", "Order_id", "Billing Day", "Total Spend"]
missing = [c for c in required if c not in df.columns]
if missing:
    raise KeyError(f"Λείπουν στήλες: {missing}")

# Date processing
df["Billing Day"] = (
    pd.to_datetime(df["Billing Day"], dayfirst=True, errors="coerce").dt.normalize())

# Amount processing
df["Total Spend"] = (
    df["Total Spend"].astype(str).str.replace(",", ".", regex=False))
df["Total Spend"] = pd.to_numeric(df["Total Spend"], errors="coerce")

# Row cleaning
df = df.dropna(subset=["Payer", "Order_id", "Billing Day", "Total Spend"])
df = df[df["Total Spend"] > 0]
print("Rows after cleaning:", len(df))
print("Unique customers:", df["Payer"].nunique())


# B) Reference date
reference_date = df["Billing Day"].max() + pd.Timedelta(days=1)
print("Reference date:", reference_date)


# C) RFM table
rfm = (df.groupby("Payer").agg(
          last_purchase=("Billing Day", "max"),
          frequency=("Order_id", "count"),
          monetary=("Total Spend", "sum")).reset_index())

# Recency in days
rfm["recency_days"] = (reference_date - rfm["last_purchase"]).dt.days
rfm = rfm.drop(columns=["last_purchase"])

print("\nRFM preview:")
print(rfm.head())
print("\nSanity checks:")
print(rfm[["recency_days", "frequency", "monetary"]].describe())
print("\nSkewness:")
print(rfm[["recency_days", "frequency", "monetary"]].skew())


# D) Preprocessing for clustering
rfm["frequency_log"] = np.log1p(rfm["frequency"])
rfm["monetary_log"]  = np.log1p(rfm["monetary"])

features = rfm[["recency_days", "frequency_log", "monetary_log"]]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(features)

print("\nPreprocessing completed.")
print("Shape of X_scaled:", X_scaled.shape)

# Plot 1: Recency distribution
plt.figure()
plt.hist(rfm["recency_days"], bins=30)
plt.xlabel("Recency (days)")
plt.ylabel("Number of customers")
plt.title("Distribution of Recency (days)")
plt.show()

# Plot 2: Frequency distribution
plt.figure()
plt.hist(rfm["frequency"], bins=30)
plt.xlabel("Frequency (number of purchases)")
plt.ylabel("Number of customers")
plt.title("Distribution of Frequency")
plt.show()

# Plot 3: Monetary distribution (raw)
plt.figure()
plt.hist(rfm["monetary"], bins=30)
plt.xlabel("Monetary (total spend)")
plt.ylabel("Number of customers")
plt.title("Distribution of Monetary (raw)")
plt.show()

# Plot 4: Monetary distribution (log-transformed)
plt.figure()
plt.hist(rfm["monetary_log"], bins=30)
plt.xlabel("log(1 + Monetary)")
plt.ylabel("Number of customers")
plt.title("Distribution of Monetary after log transformation")
plt.show()


# E) Selection of number of clusters
results = []

for k in range(2, 11):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)
    inertia = kmeans.inertia_
    silhouette = silhouette_score(X_scaled, labels)
    results.append((k, inertia, silhouette))

results_df = pd.DataFrame(results,columns=["k", "inertia", "silhouette"])
print(results_df)

# Elbow and Silhouette plot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

# Elbow plot
ax1.plot(results_df["k"], results_df["inertia"], "bo-")
ax1.set_xlabel("Number of clusters (k)")
ax1.set_ylabel("Inertia")
ax1.set_title("Elbow Method")
ax1.grid(True)

# Silhouette plot
ax2.plot(results_df["k"], results_df["silhouette"], "ro-")
ax2.set_xlabel("Number of clusters (k)")
ax2.set_ylabel("Silhouette Score")
ax2.set_title("Silhouette Score by k")
ax2.grid(True)

plt.tight_layout()
plt.show()

# Selection of k based on maximum silhouette score
best_k = results_df.loc[results_df["silhouette"].idxmax(), "k"]
print(f"Βέλτιστο k με βάση silhouette: {best_k}")


# F) Final K-Means clustering (k = 4)
k_final = 4

kmeans = KMeans(n_clusters=k_final, random_state=42, n_init=10)

rfm["cluster"] = kmeans.fit_predict(X_scaled)

print("Cluster sizes:")
print(rfm["cluster"].value_counts().sort_index())


# G) Cluster profiling
cluster_profile = (
    rfm.groupby("cluster")
       .agg(
           customers=("Payer", "count"),
           recency_mean=("recency_days", "mean"),
           frequency_mean=("frequency", "mean"),
           monetary_mean=("monetary", "mean"),
           monetary_sum=("monetary", "sum"),)
       .sort_values("monetary_sum", ascending=False))

print(cluster_profile)


# H) Business labeling (Customer Segments)
# Dynamic labeling based on characteristics
cluster_profile = cluster_profile.reset_index()

def assign_segment(row):
    if row["recency_mean"] < 50 and row["monetary_mean"] > 100:
        return "VIP / High-Value Active"
    elif row["recency_mean"] < 100 and row["frequency_mean"] > 2:
        return "Regular Active"
    elif row["recency_mean"] > 200:
        return "Inactive / At-Risk"
    else:
        return "Low-Value Occasional"

cluster_profile["segment"] = cluster_profile.apply(assign_segment, axis=1)
segment_map = dict(zip(cluster_profile["cluster"], cluster_profile["segment"]))
rfm["segment"] = rfm["cluster"].map(segment_map)
print(rfm[["Payer", "cluster", "segment"]].head())

# SEGMENT DISTRIBUTION
print("\n" + "="*40)
print("SEGMENT DISTRIBUTION")
print("="*40)
segment_dist = rfm["segment"].value_counts(normalize=True) * 100
for seg, pct in segment_dist.items():
    count = rfm[rfm["segment"] == seg].shape[0]
    print(f"{seg}: {count} πελάτες ({pct:.1f}%)")
    
# REVENUE CONTRIBUTION BY SEGMENT
print("\n" + "="*40)
print("REVENUE CONTRIBUTION BY SEGMENT")
print("="*40)
revenue_by_segment = rfm.groupby("segment")["monetary"].sum().sort_values(ascending=False)
total_revenue = rfm["monetary"].sum()

for seg, rev in revenue_by_segment.items():
    pct = (rev / total_revenue) * 100
    print(f"{seg}: €{rev:,.2f} ({pct:.1f}% του συνόλου)")

# CLUSTER SUMMARY REPORT
print("\n" + "="*40)
print("CLUSTER SUMMARY REPORT")
print("="*40)
for idx, row in cluster_profile.iterrows():
    print(f"\n{row['segment']}:")
    print(f"  • Πελάτες: {row['customers']}")
    print(f"  • Μέση recency: {row['recency_mean']:.1f} ημέρες")
    print(f"  • Μέση frequency: {row['frequency_mean']:.1f} αγορές")
    print(f"  • Μέσο monetary: €{row['monetary_mean']:.2f}")
    print(f"  • Συνολικά έσοδα: €{row['monetary_sum']:.2f}")

# Heatmap of Cluster Profiles (Normalized)
# Normalize for comparison
cluster_profile_norm = cluster_profile[
    ["recency_mean", "frequency_mean", "monetary_mean"]
].copy()

scaler_viz = MinMaxScaler()
cluster_profile_norm[["recency_mean", "frequency_mean", "monetary_mean"]] = \
    scaler_viz.fit_transform(cluster_profile_norm)

cluster_profile_norm["segment"] = cluster_profile["segment"]
cluster_profile_norm = cluster_profile_norm.set_index("segment")

plt.figure(figsize=(10, 6))
sns.heatmap(
    cluster_profile_norm, 
    annot=True, 
    fmt=".2f", 
    cmap="RdYlGn_r",
    cbar_kws={"label": "Normalized Score"}
)
plt.title("Cluster Profile Heatmap (Normalized)")
plt.ylabel("Customer Segment")
plt.xlabel("RFM Metric")
plt.tight_layout()
plt.show()

# Box Plots for Each Segment
# Distributions per segment
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Recency
rfm.boxplot(column="recency_days", by="segment", ax=axes[0])
axes[0].set_title("Recency Distribution by Segment")
axes[0].set_ylabel("Days")
axes[0].set_xlabel("")

# Frequency
rfm.boxplot(column="frequency", by="segment", ax=axes[1])
axes[1].set_title("Frequency Distribution by Segment")
axes[1].set_ylabel("Number of Purchases")
axes[1].set_xlabel("")

# Monetary
rfm.boxplot(column="monetary", by="segment", ax=axes[2])
axes[2].set_title("Monetary Distribution by Segment")
axes[2].set_ylabel("Total Spend (€)")
axes[2].set_xlabel("")

plt.suptitle("")
plt.tight_layout()
plt.show()
# Plot: Recency vs Monetary (log)
plt.figure()
for seg in rfm["segment"].unique():
    subset = rfm[rfm["segment"] == seg]
    plt.scatter(
        subset["recency_days"],
        subset["monetary_log"],
        label=seg,
        alpha=0.6)

plt.xlabel("Recency (days)")
plt.ylabel("log(1 + Monetary)")
plt.title("Customer Segments: Recency vs Monetary")
plt.legend()
plt.show()

# Plot: Frequency vs Monetary (log)
plt.figure()
for seg in rfm["segment"].unique():
    subset = rfm[rfm["segment"] == seg]
    plt.scatter(
        subset["frequency_log"],
        subset["monetary_log"],
        label=seg,
        alpha=0.6)

plt.xlabel("log(1 + Frequency)")
plt.ylabel("log(1 + Monetary)")
plt.title("Customer Segments: Frequency vs Monetary")
plt.legend()
plt.show()

# Customer Segments - 3D View
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

for seg in rfm["segment"].unique():
    subset = rfm[rfm["segment"] == seg]
    ax.scatter(
        subset["recency_days"],
        subset["frequency_log"],
        subset["monetary_log"],
        label=seg,
        alpha=0.6,
        s=50)

ax.set_xlabel("Recency (days)")
ax.set_ylabel("log(1 + Frequency)")
ax.set_zlabel("log(1 + Monetary)")
ax.set_title("Customer Segments - 3D View")
ax.legend()
plt.show()

# Marketing Strategies
print("\n" + "="*40)
print("RECOMMENDED ACTIONS PER SEGMENT")
print("="*40)

recommendations = {
    "VIP / High-Value Active": "Loyalty programs, exclusive offers, VIP treatment",
    "Regular Active": "Upselling, cross-selling, engagement campaigns",
    "Low-Value Occasional": "Activation campaigns, special promotions",
    "Inactive / At-Risk": "Win-back campaigns, re-engagement offers"}

for seg, action in recommendations.items():
    if seg in rfm["segment"].values:
        print(f"\n{seg}:")
        print(f"{action}")