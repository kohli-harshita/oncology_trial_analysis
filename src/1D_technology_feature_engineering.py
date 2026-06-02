import pandas as pd

from technology_mapping import (
    technology_score,
    audit_unmapped_technologies
)

print("=" * 60)
print("FEATURE ENGINEERING - TECHNOLOGY SCORING")
print("=" * 60)

# =====================================================
# LOAD DATA
# =====================================================

trial_technologies = pd.read_csv(
    "outputs/trial_technologies.csv"
)

print(f"\nRows loaded: {len(trial_technologies)}")

print("\nColumns found:")
print(trial_technologies.columns.tolist())

# =====================================================
# BASIC QC
# =====================================================

print("\nUnique NCT IDs:")
print(
    trial_technologies["nct_id"]
    .nunique()
)

print("\nSample rows:")
print(
    trial_technologies.head()
)

# =====================================================
# SCORE MAIN TECHNOLOGY
# =====================================================

trial_technologies["technology_score"] = (
    trial_technologies.apply(
        technology_score,
        axis=1,
        col="main_technology"
    )
)

# =====================================================
# AUDIT UNMAPPED TECHNOLOGIES
# =====================================================

print("\nChecking unmapped technologies...")

unmapped = audit_unmapped_technologies(
    trial_technologies,
    col="main_technology"
)

if len(unmapped) > 0:

    pd.DataFrame(
        {"unmapped_technology": sorted(unmapped)}
    ).to_csv(
        "outputs/unmapped_technologies.csv",
        index=False
    )

    print(
        "\nSaved: outputs/unmapped_technologies.csv"
    )

# =====================================================
# SUMMARY
# =====================================================

print("\nTechnology score summary")

print(
    trial_technologies["technology_score"]
    .describe()
)

print("\nTechnology frequency")

print(
    trial_technologies["main_technology"]
    .value_counts()
    .head(20)
)

# =====================================================
# SAVE
# =====================================================

trial_technologies.to_csv(
    "outputs/trial_technologies_scored.csv",
    index=False
)

print("\nSaved:")
print(
    "outputs/trial_technologies_scored.csv"
)

# =====================================================
# PREVIEW
# =====================================================

print("\nPreview")

print(
    trial_technologies[
        [
            "nct_id",
            "main_technology",
            "technology_score"
        ]
    ].head(20)
)

print("\nDone.")
# =====================================================
# CREATE ONE ROW PER TRIAL
# =====================================================

technology_summary = (
    trial_technologies
    .groupby("nct_id", as_index=False)
    .agg(
        technology_score=("technology_score", "max"),
        n_technologies=("main_technology", "nunique")
    )
)

technology_summary.to_csv(
    "outputs/trial_technology_summary.csv",
    index=False
)

print(
    "\nSaved: outputs/trial_technology_summary.csv"
)

print("\nTechnology Summary Preview")

print(
    technology_summary.head(20)
)