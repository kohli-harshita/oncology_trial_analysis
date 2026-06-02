import pandas as pd

from enrollment_mapping import PHASE_ENROLLMENT_TARGETS

print("=" * 60)
print("FEATURE ENGINEERING - ENROLLMENT SCORING")
print("=" * 60)

# =====================================================
# LOAD DATA
# =====================================================

trials = pd.read_csv(
    "outputs/trials.csv"
)

print(f"\nRows loaded: {len(trials)}")

print("\nColumns found:")
print(trials.columns.tolist())

# =====================================================
# CREATE TARGET ENROLLMENT
# =====================================================

trials["target_enrollment"] = (
    trials["phase"]
    .map(PHASE_ENROLLMENT_TARGETS)
)

# =====================================================
# CALCULATE ENROLLMENT SCORE
# =====================================================

def calculate_enrollment_score(row):

    enrollment = row["enrollment"]
    target = row["target_enrollment"]

    if pd.isna(enrollment):
        return None

    if pd.isna(target):
        return None

    if target == 0:
        return None

    return round(
        min(enrollment / target, 1.0),
        3
    )

trials["enrollment_score"] = (
    trials.apply(
        calculate_enrollment_score,
        axis=1
    )
)

# =====================================================
# CHECK UNMAPPED PHASES
# =====================================================

unmapped = trials[
    trials["target_enrollment"].isna()
]

print(
    f"\nTrials with unmapped phase: {len(unmapped)}"
)

if len(unmapped) > 0:

    print("\nUnmapped phases:")

    print(
        unmapped["phase"]
        .value_counts()
    )

    unmapped[
        ["phase"]
    ].drop_duplicates().to_csv(
        "outputs/unmapped_enrollment_phases.csv",
        index=False
    )

    print(
        "Saved: outputs/unmapped_enrollment_phases.csv"
    )

# =====================================================
# SUMMARY
# =====================================================

print("\nEnrollment Score Summary")

print(
    trials["enrollment_score"]
    .describe()
)

print("\nTarget Enrollment Distribution")

print(
    trials["target_enrollment"]
    .value_counts()
    .sort_index()
)

# =====================================================
# SAVE OUTPUT
# =====================================================

trials.to_csv(
    "outputs/trials_enrollment_scored.csv",
    index=False
)

print(
    "\nSaved: outputs/trials_enrollment_scored.csv"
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
            "enrollment",
            "target_enrollment",
            "enrollment_score"
        ]
    ].head(20)
)

print("\nDone.")