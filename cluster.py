"""Member 3: group districts that behave alike.

Input : data/processed.csv                (made by prepare_data.py)
Output: outputs/clusters.csv              (for Member 4)
        outputs/cluster_metrics.csv, outputs/cluster_profile.csv, outputs/cluster_plot.html
        models/cluster.joblib
Run   : python cluster.py

Uses the last 12 months before the test period, one row per district:
  demand      = typical tonnes given out per month
  share_given = % of the allocated food that was given out (stands in for delivery, we have no delivery data)
Not used on purpose:
  allocated       moves exactly like demand (correlation 1.00), so it would count the same thing twice
  available_stock is SIMULATED at random, so groups made from it would mean nothing
allocated is still shown in the profile table.
"""
import os

import joblib
import pandas as pd
import plotly.express as px
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from contract import SCHEMAS, load, split_by_time, validate

FEATURES = ["demand", "share_given"]
WORDS = {"demand": ("large districts", "small districts"),
         "share_given": ("most food given out", "least food given out")}


def profile(rows, months):
    """One row per district, from the latest months of the rows given."""
    recent = rows[rows["month"] > rows["month"].max() - pd.DateOffset(months=months)]
    g = recent.groupby("district")
    return pd.DataFrame({
        "demand": g["distributed"].median(),
        "share_given": 100 * g["distributed"].sum() / g["allocated"].sum(),
        "allocated": g["allocated"].median(),
        "not_given_out": (g["allocated"].sum() - g["distributed"].sum()) / g.size()})


def scale_and_group(table, k, features=FEATURES):
    scaler = StandardScaler().fit(table[features])      # so tonnes do not drown out percentages
    scaled = scaler.transform(table[features])
    return scaler, scaled, KMeans(k, n_init=20, random_state=42).fit(scaled)


def group_name(centre):
    """Name a group after its most unusual feature. Within 0.7 of average on both counts as typical."""
    strongest = max(FEATURES, key=lambda f: abs(centre[f]))
    if abs(centre[strongest]) < 0.7:
        return "Typical districts"
    return WORDS[strongest][0 if centre[strongest] > 0 else 1].capitalize()


if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    train, val, _ = split_by_time(load("data/processed.csv", "processed"))
    before_test = pd.concat([train, val])
    table = profile(before_test, months=12)

    # Silhouette: 1 = very clear groups, 0 = overlapping. Hierarchical is a second opinion.
    metrics = []
    for k in range(2, 7):
        _, scaled, km = scale_and_group(table, k)
        other = AgglomerativeClustering(k).fit_predict(scaled)
        metrics.append({"groups": k, "kmeans_silhouette": silhouette_score(scaled, km.labels_),
                        "hierarchical_silhouette": silhouette_score(scaled, other),
                        "smallest_group": pd.Series(km.labels_).value_counts().min()})
    metrics = pd.DataFrame(metrics)
    metrics.to_csv("outputs/cluster_metrics.csv", index=False)
    best_k = int(metrics.loc[metrics["kmeans_silhouette"].idxmax(), "groups"])

    scaler, _, model = scale_and_group(table, best_k)
    names = {i: group_name(dict(zip(FEATURES, c))) for i, c in enumerate(model.cluster_centers_)}
    table["cluster_id"] = model.labels_
    table["cluster_name"] = table["cluster_id"].map(names)
    table = table.reset_index()
    validate(table, "clusters")[SCHEMAS["clusters"]].to_csv("outputs/clusters.csv", index=False)
    table.round(1).to_csv("outputs/cluster_profile.csv", index=False)
    joblib.dump({"features": FEATURES, "scaler": scaler, "model": model, "names": names}, "models/cluster.joblib")

    # Do the groups stay the same if we look at 24 months instead of 12? 1 = same groups, 0 = random
    longer = scale_and_group(profile(before_test, months=24), best_k)[2].labels_
    stability = adjusted_rand_score(table["cluster_id"], longer)

    fig = px.scatter(table, x="demand", y="share_given", color="cluster_name", text="district",
                     labels={"demand": "Tonnes given out per month", "share_given": "Share of allocation given out (%)",
                             "cluster_name": "Group"}, title="Groups of districts")
    fig.update_traces(textposition="top center", textfont_size=9, marker_size=10)
    fig.write_html("outputs/cluster_plot.html")

    print(metrics.round(2).to_string(index=False))
    print(f"\nChosen: {best_k} groups. Match with groups from 24 months: {stability:.2f}\n")
    print(table.groupby("cluster_name").agg(districts=("district", "size"), demand=("demand", "mean"),
          share_given=("share_given", "mean"), not_given_out=("not_given_out", "mean")).round(1).to_string())
    for name, g in table.groupby("cluster_name"):
        print(f"\n{name}: {', '.join(g['district'])}")