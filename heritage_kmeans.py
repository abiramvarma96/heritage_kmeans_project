"""
K-Means Clustering of Heritage Sites by Footfall and Preservation Urgency
for Digitization Prioritization                              (SIH26063)
Author: Kanumuri Karthikeya

PIPELINE
  STEP 1  Compile features (footfall, accessibility, preservation urgency)
  STEP 2  Exploratory data analysis
  STEP 3  Preprocessing (log transform + standard scaling)
  STEP 4  Choose k  (elbow, silhouette, Davies-Bouldin, Calinski-Harabasz)
  STEP 5  Fit K-Means, profile clusters, assign digitization-priority tiers
  STEP 6  Visualise clusters (PCA, pairplot, radar)
  STEP 7  Validate against heritage-department risk assessments
  STEP 8  Stability check + export results

USAGE
  python heritage_kmeans.py                 -> runs on synthetic demo data
  python heritage_kmeans.py my_sites.csv    -> runs on your real CSV
     (CSV must have the columns listed in FEATURES, plus 'site_name'.
      Optional column 'dept_risk' (Low/Medium/High/Critical) enables STEP 7.)
Graphs are saved in ./figures
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (silhouette_score, silhouette_samples,
                             davies_bouldin_score, calinski_harabasz_score,
                             adjusted_rand_score, normalized_mutual_info_score)

warnings.filterwarnings("ignore")
RNG = 42
np.random.seed(RNG)
sns.set_theme(style="whitegrid", context="notebook")
os.makedirs("figures", exist_ok=True)


def save(name):
    plt.tight_layout()
    plt.savefig(f"figures/{name}.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   saved figures/{name}.png")


# ---------------------------------------------------------------------------
# STEP 1 - COMPILE FEATURES
# ---------------------------------------------------------------------------
# Each monastery is described by three feature families:
#   FOOTFALL      -> how many people visit (public demand + physical wear)
#   ACCESSIBILITY -> how hard it is to reach (remote sites benefit most from
#                    virtual access)
#   URGENCY       -> physical condition and hazards (how soon the heritage
#                    could be lost, so it must be documented first)
FEATURES = [
    "annual_footfall",        # visitors per year
    "distance_to_road_km",    # accessibility: distance from motorable road
    "altitude_m",             # accessibility: altitude (harder access/climate)
    "months_inaccessible",    # accessibility: months/year closed by snow etc.
    "structural_damage_idx",  # urgency: 0-100 condition survey score
    "mural_deterioration_idx",# urgency: 0-100 for murals/manuscripts/thangkas
    "moisture_exposure_idx",  # urgency: 0-100 climate/humidity exposure
    "seismic_risk_idx",       # urgency: 0-100 earthquake/landslide hazard
    "site_age_years",         # urgency: older sites are generally more fragile
]
LOG_FEATURES = ["annual_footfall", "distance_to_road_km"]  # right-skewed


def make_synthetic_data(n=150):
    """Creates a realistic demo dataset. Replace with real data when ready.
    Also simulates the heritage-department risk rating used in STEP 7."""
    rng = np.random.default_rng(RNG)
    regions = ["Sikkim", "Ladakh", "Spiti (HP)", "Tawang (AR)", "Darjeeling"]
    # three hidden 'archetypes' so clusters exist in the data
    arche = rng.choice(3, size=n, p=[0.40, 0.35, 0.25])
    rows = []
    for a in arche:
        if a == 0:    # popular, easy-to-reach, moderately worn
            foot = rng.lognormal(10.5, 0.6); dist = rng.gamma(1.5, 1.0)
            alt = rng.normal(2000, 500); inacc = rng.integers(0, 2)
            dmg, mur, moi, sei = (rng.normal(m, 10) for m in (40, 40, 45, 45))
            age = rng.normal(250, 80)
        elif a == 1:  # remote, rarely visited, fragile
            foot = rng.lognormal(6.5, 0.7); dist = rng.gamma(4, 5.0)
            alt = rng.normal(4000, 400); inacc = rng.integers(3, 8)
            dmg, mur, moi, sei = (rng.normal(m, 10) for m in (72, 75, 60, 65))
            age = rng.normal(550, 120)
        else:         # moderate footfall, urgent decay
            foot = rng.lognormal(8.8, 0.5); dist = rng.gamma(2.5, 3.0)
            alt = rng.normal(3000, 500); inacc = rng.integers(1, 5)
            dmg, mur, moi, sei = (rng.normal(m, 9) for m in (65, 60, 75, 55))
            age = rng.normal(400, 100)
        rows.append([foot, dist, alt, inacc, dmg, mur, moi, sei, age])
    df = pd.DataFrame(rows, columns=FEATURES)
    df[FEATURES[4:8]] = df[FEATURES[4:8]].clip(0, 100)
    df["site_age_years"] = df["site_age_years"].clip(40, 1100)
    df["annual_footfall"] = df["annual_footfall"].round().astype(int)
    df["altitude_m"] = df["altitude_m"].clip(800, 5000).round()
    df.insert(0, "site_name", [f"Monastery_{i+1:03d}" for i in range(n)])
    df.insert(1, "region", rng.choice(regions, n))

    # Simulated department assessment: an INDEPENDENT expert score built mostly
    # from damage/deterioration/seismic + noise, then binned into 4 classes.
    latent = (0.30 * df.structural_damage_idx + 0.25 * df.mural_deterioration_idx
              + 0.15 * df.moisture_exposure_idx + 0.15 * df.seismic_risk_idx
              + 0.15 * df.site_age_years / 11 + rng.normal(0, 4, n))
    df["dept_risk"] = pd.cut(latent, bins=[-1, np.quantile(latent, .30),
                             np.quantile(latent, .62), np.quantile(latent, .87), 1e9],
                             labels=["Low", "Medium", "High", "Critical"])
    return df


if len(sys.argv) > 1:
    df = pd.read_csv(sys.argv[1])
    print(f"Loaded real data: {df.shape}")
else:
    df = make_synthetic_data()
    df.to_csv("heritage_sites_dataset.csv", index=False)
    print(f"Generated synthetic demo data: {df.shape} -> heritage_sites_dataset.csv")

df = df.dropna(subset=FEATURES).reset_index(drop=True)
print(df.head(), "\n")
print(df[FEATURES].describe().T.round(1), "\n")

# ---------------------------------------------------------------------------
# STEP 2 - EXPLORATORY DATA ANALYSIS
# ---------------------------------------------------------------------------
# WHY: check skewness, outliers, and which features are correlated. Highly
# correlated features double-count the same information in K-Means distance.
print("STEP 2: EDA")

fig, axes = plt.subplots(3, 3, figsize=(14, 10))
for ax, col in zip(axes.ravel(), FEATURES):
    sns.histplot(df[col], kde=True, ax=ax, color="#2a6f97")
    ax.set_title(f"{col}  (skew={df[col].skew():.2f})")
fig.suptitle("Feature distributions (note skewed footfall / distance)", y=1.01)
save("01_feature_distributions")

plt.figure(figsize=(9, 7))
sns.heatmap(df[FEATURES].corr(), annot=True, fmt=".2f", cmap="coolwarm",
            center=0, square=True, cbar_kws={"shrink": .8})
plt.title("Feature correlation matrix")
save("02_correlation_heatmap")

if "region" in df:
    plt.figure(figsize=(9, 5))
    sns.boxplot(data=df, x="region", y="annual_footfall", hue="region", palette="Set2", legend=False)
    plt.yscale("log"); plt.title("Footfall by region (log scale)")
    save("03_footfall_by_region")

# ---------------------------------------------------------------------------
# STEP 3 - PREPROCESSING
# ---------------------------------------------------------------------------
# K-Means uses Euclidean distance, so:
#  (a) log1p reduces the skew of footfall/distance, so a few huge values
#      don't dominate;
#  (b) StandardScaler gives every feature mean 0, std 1, so footfall
#      (thousands) doesn't swamp a 0-100 index.
print("\nSTEP 3: Preprocessing")
X = df[FEATURES].copy()
X[LOG_FEATURES] = np.log1p(X[LOG_FEATURES])
scaler = StandardScaler()
Xs = scaler.fit_transform(X)
print("   scaled matrix:", Xs.shape, "| mean~0:", Xs.mean().round(3), "std~1:", Xs.std().round(3))

# ---------------------------------------------------------------------------
# STEP 4 - CHOOSING k
# ---------------------------------------------------------------------------
# No single metric is decisive, so we compare four:
#  Inertia (elbow)   : within-cluster sum of squares, look for the bend
#  Silhouette        : higher = tighter, better-separated clusters (-1..1)
#  Davies-Bouldin    : lower = better
#  Calinski-Harabasz : higher = better
print("\nSTEP 4: Selecting k")
K_RANGE = range(2, 11)
res = []
for k in K_RANGE:
    km = KMeans(n_clusters=k, n_init=20, random_state=RNG).fit(Xs)
    res.append(dict(k=k, inertia=km.inertia_,
                    silhouette=silhouette_score(Xs, km.labels_),
                    davies_bouldin=davies_bouldin_score(Xs, km.labels_),
                    calinski=calinski_harabasz_score(Xs, km.labels_)))
res = pd.DataFrame(res)
print(res.round(3).to_string(index=False))

fig, ax = plt.subplots(1, 4, figsize=(20, 4))
for a, (col, title, c) in zip(ax, [("inertia", "Elbow (inertia) - find the bend", "#1d3557"),
                                   ("silhouette", "Silhouette - higher better", "#2a9d8f"),
                                   ("davies_bouldin", "Davies-Bouldin - lower better", "#e76f51"),
                                   ("calinski", "Calinski-Harabasz - higher better", "#6a4c93")]):
    a.plot(res.k, res[col], "o-", color=c); a.set_title(title); a.set_xlabel("k")
# k=2 often wins silhouette trivially (just "big vs small"), which is too
# coarse for a priority list. So we pick the best silhouette among k = 3..5,
# giving the department a usable number of priority tiers.
K = int(res[res.k.between(3, 5)].sort_values("silhouette").iloc[-1].k)
for a in ax: a.axvline(K, ls="--", color="grey")
save("04_choose_k_metrics")
print(f"   global best silhouette k = {int(res.loc[res.silhouette.idxmax(), 'k'])}; "
      f"using K = {K} (best within 3-5)")

# ---------------------------------------------------------------------------
# STEP 5 - FIT K-MEANS AND BUILD PRIORITY TIERS
# ---------------------------------------------------------------------------
print("\nSTEP 5: Fitting K-Means")
km = KMeans(n_clusters=K, n_init=50, random_state=RNG).fit(Xs)
df["cluster"] = km.labels_

# Cluster profile in ORIGINAL units (median is robust to skew)
profile = df.groupby("cluster")[FEATURES].median().round(1)
profile.insert(0, "n_sites", df.cluster.value_counts().sort_index())
print(profile.to_string())

# Digitization Priority Score per cluster (computed from centroids, z-units).
# Reasoning: digitize first what is (1) most at risk of loss  [urgency, w=0.60],
# (2) most used/visited, so wear and public value are highest [footfall, w=0.15],
# (3) hardest to reach physically, so virtual access adds most [inaccess., w=0.25].
cent = pd.DataFrame(km.cluster_centers_, columns=FEATURES)
urgency = cent[["structural_damage_idx", "mural_deterioration_idx",
                "moisture_exposure_idx", "seismic_risk_idx", "site_age_years"]].mean(axis=1)
inaccess = cent[["distance_to_road_km", "altitude_m", "months_inaccessible"]].mean(axis=1)
foot = cent["annual_footfall"]
cent["priority_score"] = 0.60 * urgency + 0.25 * inaccess + 0.15 * foot
order = cent["priority_score"].rank(ascending=False).astype(int)   # 1 = highest
tier_names = {1: "Tier 1 - Digitize Immediately", 2: "Tier 2 - High Priority",
              3: "Tier 3 - Medium Priority", 4: "Tier 4 - Routine/Monitor",
              5: "Tier 5 - Low"}
cluster_to_tier = {c: int(order[c]) for c in range(K)}
df["priority_tier"] = df.cluster.map(cluster_to_tier)
df["priority_label"] = df.priority_tier.map(tier_names)
df["priority_score"] = df.cluster.map(cent["priority_score"])
print("\n   cluster -> tier:", cluster_to_tier)

TIER_COLORS = {1: "#d00000", 2: "#f48c06", 3: "#ffba08", 4: "#52b788", 5: "#2d6a4f"}
tier_pal = {t: TIER_COLORS[t] for t in sorted(df.priority_tier.unique())}

# silhouette plot: how well each site fits its cluster
sil = silhouette_samples(Xs, df.cluster)
plt.figure(figsize=(8, 6)); y0 = 0
for t in sorted(df.priority_tier.unique()):
    vals = np.sort(sil[df.priority_tier == t])
    plt.fill_betweenx(np.arange(y0, y0 + len(vals)), 0, vals, color=tier_pal[t], alpha=.8)
    plt.text(-0.08, y0 + len(vals) / 2, f"T{t}"); y0 += len(vals) + 3
plt.axvline(sil.mean(), color="k", ls="--", label=f"mean = {sil.mean():.2f}")
plt.xlabel("Silhouette coefficient"); plt.title("Silhouette plot per cluster")
plt.legend(); save("05_silhouette_plot")

# ---------------------------------------------------------------------------
# STEP 6 - VISUALISING THE CLUSTERS
# ---------------------------------------------------------------------------
print("\nSTEP 6: Visualisation")

# 6a. PCA: squash 9 dimensions to 2 so clusters can be seen
pca = PCA(n_components=2, random_state=RNG).fit(Xs)
P = pca.transform(Xs); Pc = pca.transform(km.cluster_centers_)
plt.figure(figsize=(9, 7))
sns.scatterplot(x=P[:, 0], y=P[:, 1], hue=df.priority_label, palette={tier_names[t]: c for t, c in tier_pal.items()},
                hue_order=[tier_names[t] for t in sorted(tier_pal)], s=70, edgecolor="k")
plt.scatter(Pc[:, 0], Pc[:, 1], marker="X", s=300, c="black", label="Centroids")
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
plt.title("K-Means clusters in PCA space"); plt.legend(fontsize=8)
save("06_pca_clusters")

# 6b. PCA loadings: what do the axes mean?
load = pd.DataFrame(pca.components_.T, index=FEATURES, columns=["PC1", "PC2"])
plt.figure(figsize=(6, 6)); sns.heatmap(load, annot=True, cmap="vlag", center=0, fmt=".2f")
plt.title("PCA loadings (feature contribution)"); save("07_pca_loadings")

# 6c. The project's two headline axes: footfall vs. preservation urgency
df["urgency_index"] = df[["structural_damage_idx", "mural_deterioration_idx",
                          "moisture_exposure_idx", "seismic_risk_idx"]].mean(axis=1)
plt.figure(figsize=(9, 7))
sns.scatterplot(data=df, x="annual_footfall", y="urgency_index", hue="priority_tier",
                palette=tier_pal, size="distance_to_road_km", sizes=(30, 300),
                edgecolor="k", alpha=.85)
plt.xscale("log"); plt.xlabel("Annual footfall (log scale)")
plt.ylabel("Preservation urgency index (0-100)")
plt.title("Footfall vs. preservation urgency (bubble size = distance from road)")
plt.axhline(df.urgency_index.median(), ls=":", c="grey")
plt.axvline(df.annual_footfall.median(), ls=":", c="grey")
plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
save("08_footfall_vs_urgency")

# 6d. Cluster centroid heatmap (z-scores): the cluster 'fingerprint'
cz = pd.DataFrame(km.cluster_centers_, columns=FEATURES)
cz.index = [f"Tier {cluster_to_tier[c]} (C{c})" for c in range(K)]
cz = cz.sort_index()
plt.figure(figsize=(11, 4 + K * .4))
sns.heatmap(cz, annot=True, fmt=".2f", cmap="RdYlBu_r", center=0)
plt.title("Cluster centroids (standardised values: red = high, blue = low)")
save("09_centroid_heatmap")

# 6e. Radar chart of the families
fam = pd.DataFrame({"Footfall": cent["annual_footfall"], "Inaccessibility": inaccess,
                    "Urgency": urgency})
fam.index = [f"Tier {cluster_to_tier[c]}" for c in range(K)]
labels = list(fam.columns); ang = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
ang += ang[:1]
fig = plt.figure(figsize=(7, 7)); ax = plt.subplot(111, polar=True)
for t, row in fam.sort_index().iterrows():
    v = row.tolist() + row.tolist()[:1]
    c = TIER_COLORS[int(t.split()[1])]
    ax.plot(ang, v, color=c, lw=2, label=t); ax.fill(ang, v, color=c, alpha=.15)
ax.set_xticks(ang[:-1]); ax.set_xticklabels(labels); ax.set_title("Cluster profile radar", y=1.1)
ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1)); save("10_radar_profiles")

# 6f. Boxplots of key features per tier
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, col in zip(axes.ravel(), ["annual_footfall", "distance_to_road_km", "altitude_m",
                                  "structural_damage_idx", "mural_deterioration_idx",
                                  "site_age_years"]):
    sns.boxplot(data=df, x="priority_tier", y=col, hue="priority_tier", palette=tier_pal, legend=False, ax=ax)
    if col == "annual_footfall": ax.set_yscale("log")
    ax.set_title(col)
fig.suptitle("Feature distribution by priority tier", y=1.01); save("11_boxplots_by_tier")

# 6g. Cluster sizes
plt.figure(figsize=(7, 4))
cnt = df.priority_tier.value_counts().sort_index()
plt.bar([f"Tier {t}" for t in cnt.index], cnt.values, color=[tier_pal[t] for t in cnt.index])
for i, v in enumerate(cnt.values): plt.text(i, v + .5, str(v), ha="center")
plt.title("Number of sites per priority tier"); plt.ylabel("Sites"); save("12_tier_sizes")

# ---------------------------------------------------------------------------
# STEP 7 - VALIDATION AGAINST HERITAGE-DEPARTMENT RISK ASSESSMENTS
# ---------------------------------------------------------------------------
# The department's rating (Low/Medium/High/Critical) is an INDEPENDENT expert
# judgement. If the unsupervised clusters are meaningful, higher-priority tiers
# should contain more High/Critical sites. We test this with:
#   - cross-tab / heatmap       : visual agreement
#   - Spearman correlation      : monotonic agreement (tier vs risk ordinal)
#   - Kruskal-Wallis test       : do risk levels differ significantly by tier?
#   - ARI / NMI                 : cluster-vs-label agreement (chance-corrected)
#   - Tier-1/2 recall on Critical: do we catch the sites that matter most?
print("\nSTEP 7: Validation")
if "dept_risk" in df.columns:
    risk_order = ["Low", "Medium", "High", "Critical"]
    df["dept_risk"] = pd.Categorical(df.dept_risk, categories=risk_order, ordered=True)
    df["risk_num"] = df.dept_risk.cat.codes        # 0..3

    ct = pd.crosstab(df.priority_tier, df.dept_risk)
    ctn = ct.div(ct.sum(axis=1), axis=0) * 100
    print(ct.to_string())

    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    sns.heatmap(ct, annot=True, fmt="d", cmap="Reds", ax=ax[0]); ax[0].set_title("Counts")
    sns.heatmap(ctn, annot=True, fmt=".0f", cmap="Reds", ax=ax[1]); ax[1].set_title("Row %")
    for a in ax: a.set_xlabel("Department risk rating"); a.set_ylabel("K-Means priority tier")
    fig.suptitle("Validation: K-Means tiers vs. department risk assessment"); save("13_validation_crosstab")

    ctn.plot(kind="bar", stacked=True, figsize=(9, 5),
             color=["#52b788", "#ffba08", "#f48c06", "#d00000"])
    plt.ylabel("% of sites in tier"); plt.xlabel("Priority tier"); plt.xticks(rotation=0)
    plt.title("Risk-rating composition of each tier"); plt.legend(title="Dept risk")
    save("14_validation_stacked")

    rho, p_rho = stats.spearmanr(-df.priority_tier, df.risk_num)   # tier1 = highest
    groups = [g.risk_num.values for _, g in df.groupby("priority_tier")]
    H, p_kw = stats.kruskal(*groups)
    ari = adjusted_rand_score(df.dept_risk.astype(str), df.cluster)
    nmi = normalized_mutual_info_score(df.dept_risk.astype(str), df.cluster)
    crit = df[df.dept_risk == "Critical"]
    top2 = (crit.priority_tier <= 2).mean() * 100
    top1 = (crit.priority_tier == 1).mean() * 100
    print(f"\n   Spearman rho (priority vs risk) = {rho:.3f}  (p={p_rho:.2e})")
    print(f"   Kruskal-Wallis H = {H:.2f}  (p={p_kw:.2e})")
    print(f"   Adjusted Rand Index = {ari:.3f} | NMI = {nmi:.3f}")
    print(f"   Critical sites in Tier 1: {top1:.0f}% | in Tier 1-2: {top2:.0f}%")

    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df, x="priority_tier", y="risk_num", hue="priority_tier", palette=tier_pal, legend=False)
    sns.stripplot(data=df, x="priority_tier", y="risk_num", color="k", alpha=.35, jitter=.2)
    plt.yticks(range(4), risk_order); plt.ylabel("Dept risk rating")
    plt.title(f"Risk by tier (Spearman rho={rho:.2f}, Kruskal-Wallis p={p_kw:.1e})")
    save("15_validation_risk_by_tier")

    plt.figure(figsize=(6, 4))
    names = ["Spearman rho", "NMI", "ARI", "Critical in\nTier 1-2"]
    vals = [rho, nmi, ari, top2 / 100]
    plt.bar(names, vals, color="#2a6f97"); plt.ylim(0, 1)
    for i, v in enumerate(vals): plt.text(i, v + .02, f"{v:.2f}", ha="center")
    plt.title("Validation scorecard"); save("16_validation_scorecard")
else:
    print("   No 'dept_risk' column found; skipping validation. Add it to enable STEP 7.")

# ---------------------------------------------------------------------------
# STEP 8 - STABILITY CHECK + EXPORT
# ---------------------------------------------------------------------------
# K-Means depends on random initialisation; a trustworthy result should be
# reproducible. We refit with 30 different seeds and compare each with the final
# solution using ARI (1.0 = identical partition).
print("\nSTEP 8: Stability + export")
aris = [adjusted_rand_score(df.cluster, KMeans(K, n_init=5, random_state=s).fit(Xs).labels_)
        for s in range(30)]
plt.figure(figsize=(7, 4)); sns.histplot(aris, bins=10, color="#2a6f97")
plt.xlabel("ARI vs final clustering"); plt.title(f"Stability over 30 seeds (mean ARI={np.mean(aris):.3f})")
save("17_stability")

out = df.sort_values(["priority_tier", "urgency_index"], ascending=[True, False])
out.drop(columns=[c for c in ["risk_num"] if c in out]).to_csv("digitization_priority_list.csv", index=False)
print("   saved digitization_priority_list.csv")
print("\nTop 10 sites to digitize first:")
print(out[["site_name", "priority_label", "annual_footfall", "urgency_index"]].head(10).to_string(index=False))
print("\nDone.")
