import pandas as pd

from phase_mapping import PHASE_WEIGHTS

print("=" * 60)
print("FEATURE ENGINEERING - PHASE SCORING")
print("=" * 60)

# =====================================================
# LOAD TRIAL TABLE
# =====================================================

trials = pd.read_csv(
    "outputs/trials.csv"
)

print(f"\nRows loaded: {len(trials)}")

print("\nColumns found:")
print(trials.columns.tolist())

# =====================================================
# CHECK PHASE VALUES
# =====================================================

print("\nUnique phase values:")

print(
    trials["phase"]
    .dropna()
    .unique()
)

# =====================================================
# CREATE PHASE SCORE
# =====================================================

trials["phase_score"] = (
    trials["phase"]
    .map(PHASE_WEIGHTS)
)

# =====================================================
# HANDLE UNMAPPED PHASES
# =====================================================

unmapped = trials[
    trials["phase_score"].isna()
]

print(
    f"\nUnmapped phases: {len(unmapped)}"
)

if len(unmapped) > 0:

    print("\nUnmapped phase values:")

    print(
        unmapped["phase"]
        .value_counts()
    )

    unmapped[
        ["phase"]
    ].drop_duplicates().to_csv(
        "outputs/unmapped_phases.csv",
        index=False
    )

    print(
        "\nSaved: outputs/unmapped_phases.csv"
    )

# =====================================================
# SUMMARY
# =====================================================

print("\nPhase score summary")

print(
    trials["phase_score"]
    .describe()
)

print("\nPhase distribution")

print(
    trials["phase"]
    .value_counts()
)

# =====================================================
# SAVE
# =====================================================

trials.to_csv(
    "outputs/trials_phase_scored.csv",
    index=False
)

print("\nSaved:")
print(
    "outputs/trials_phase_scored.csv"
)

# =====================================================
# PREVIEW
# =====================================================

print("\nPreview")

print(
    trials[
        [
            "nct_id",
            "phase",
            "phase_score"
        ]
    ].head(20)
)

print("\nDone.")