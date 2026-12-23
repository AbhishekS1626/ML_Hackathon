"""Member 3, extra check: would 4 variables make better groups than the 2 used in cluster.py?

Input : data/processed.csv
Output: outputs/cluster_comparison.csv
Run   : python cluster_compare.py      (does not change outputs/clusters.csv)

  demand      = median tonnes given out per month
  supply      = how much the allocation moves: standard deviation / mean
  share_given = % of the allocated food that was given out (delivery)
  stock       = median stock / food given out. SIMULATED at random
"""
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, silhouette_score

from cluster import FEATURES, profile, scale_and_group
from contract import load, split_by_time
from prepare_data import simulate_stock

VERSIONS = {"2 variables": FEATURES, "4 variables": ["demand", "supply", "share_given", "stock"]}
REDRAWS = 20        # other stock draws, to see if the groups depend on the simulation


def profile_4(rows, months):
    recent = rows[rows["month"] > rows["month"].max() - pd.DateOffset(months=months)]
    allocated = recent.groupby("district")["allocated"]
    cover = recent["available_stock"] / recent["distributed"]
    return profile(rows, months).assign(supply=allocated.std() / allocated.mean(),
                                        stock=cover.groupby(recent["district"]).median())


def sizes(labels):
    return " / ".join(str(n) for n in pd.Series(labels).value_counts())


if __name__ == "__main__":
    processed = load("data/processed.csv", "processed")
    train, val, test = split_by_time(processed)
    before_test = pd.concat([train, val])
    table, longer = profile_4(before_test, 12), profile_4(before_test, 24)
    redrawn = []
    for seed in range(REDRAWS):
        drawn, _ = simulate_stock(processed.drop(columns="available_stock"), seed)
        redrawn.append(profile_4(drawn[drawn["month"] < test["month"].min()], 12))

    result = []
    for version, features in VERSIONS.items():
        for k in range(2, 7):
            _, scaled, km = scale_and_group(table, k, features)
            other = AgglomerativeClustering(k).fit_predict(scaled)
            _, scaled_24, km_24 = scale_and_group(longer, k, features)
            result.append({
                "version": version, "groups": k,
                "kmeans_silhouette": silhouette_score(scaled, km.labels_),
                "hierarchical_silhouette": silhouette_score(scaled, other),
                # Match with groups from 24 months: 1 = same groups, 0 = random
                "kmeans_stability": adjusted_rand_score(km.labels_, km_24.labels_),
                "hierarchical_stability": adjusted_rand_score(other, AgglomerativeClustering(k).fit_predict(scaled_24)),
                # Match with groups made from other stock draws
                "kmeans_match_other_stock": sum(adjusted_rand_score(km.labels_, scale_and_group(t, k, features)[2].labels_)
                                                for t in redrawn) / REDRAWS,
                "kmeans_sizes": sizes(km.labels_), "hierarchical_sizes": sizes(other)})
    result = pd.DataFrame(result)
    result.to_csv("outputs/cluster_comparison.csv", index=False)
    print(result.round(2).to_string(index=False))
