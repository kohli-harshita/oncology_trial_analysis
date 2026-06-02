import pandas as pd

from indication_mapping import (
    INDICATION_CANONICAL_MAP,
    INDICATION_WEIGHTS
)

print("=" * 60)
print("FEATURE ENGINEERING - INDICATION SCORING")
print("=" * 60)

# =====================================================
# LOAD DATA
# =====================================================

trial_indications = pd.read_csv(
    "outputs/trial_indications.csv"
)

print(f"\nRows loaded: {len(trial_indications)}")

# =====================================================
# BASIC QC
# =====================================================

print("\nColumns found:")
print(trial_indications.columns.tolist())

print("\nUnique raw indications:")
print(
    trial_indications["indication"]
    .nunique()
)

# =====================================================
# MAP RAW INDICATIONS TO CANONICAL INDICATIONS
# =====================================================

trial_indications["canonical_indication"] = (
    trial_indications["indication"]
    .map(INDICATION_CANONICAL_MAP)
)

# Fill unmapped values

trial_indications["canonical_indication"] = (
    trial_indications["canonical_indication"]
    .fillna("Unknown")
)

# =====================================================
# ASSIGN LITERATURE-INFORMED INDICATION SCORE
# =====================================================

trial_indications["indication_score"] = (
    trial_indications["canonical_indication"]
    .map(INDICATION_WEIGHTS)
)

trial_indications["indication_score"] = (
    trial_indications["indication_score"]
    .fillna(
        INDICATION_WEIGHTS["Unknown"]
    )
)

# =====================================================
# QC CHECKS
# =====================================================

print("\nUnique canonical indications:")
print(
    trial_indications["canonical_indication"]
    .nunique()
)

print("\nIndication score summary:")
print(
    trial_indications["indication_score"]
    .describe()
)

print("\nTop 20 canonical indications:")
print(
    trial_indications["canonical_indication"]
    .value_counts()
    .head(20)
)

# =====================================================
# UNMAPPED INDICATIONS
# =====================================================

unmapped = trial_indications[
    trial_indications["canonical_indication"]
    == "Unknown"
]

print(f"\nUnmapped rows: {len(unmapped)}")

if len(unmapped) > 0:

    unmapped[
        ["indication"]
    ].drop_duplicates().to_csv(
        "outputs/unmapped_indications.csv",
        index=False
    )

    print(
        "Saved: outputs/unmapped_indications.csv"
    )

# =====================================================
# SAVE SCORED FILE
# =====================================================

trial_indications.to_csv(
    "outputs/trial_indications_scored.csv",
    index=False
)

print("\nSaved:")
print("outputs/trial_indications_scored.csv")

# =====================================================
# SAMPLE OUTPUT
# =====================================================

print("\nSample rows:")
print(
    trial_indications[
        [
            "nct_id",
            "indication",
            "canonical_indication",
            "indication_score"
        ]
    ].head(10)
)

print("\nDone.")