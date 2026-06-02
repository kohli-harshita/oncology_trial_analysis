import pandas as pd

print("=" * 60)
print("SUCCESS SCORE MODELING")
print("=" * 60)

# =====================================================
# LOAD FILES
# =====================================================

phase = pd.read_csv(
    "outputs/trials_phase_scored.csv"
)

enrollment = pd.read_csv(
    "outputs/trials_enrollment_scored.csv"
)

indication = pd.read_csv(
    "outputs/trial_indication_summary.csv"
)

technology = pd.read_csv(
    "outputs/trial_technology_summary.csv"
)

# =====================================================
# KEEP ONLY REQUIRED COLUMNS
# =====================================================

phase = phase[
    [
        "nct_id",
        "phase_score"
    ]
].drop_duplicates()

enrollment = enrollment[
    [
        "nct_id",
        "enrollment_score"
    ]
].drop_duplicates()

indication = indication[
    [
        "nct_id",
        "indication_score"
    ]
].drop_duplicates()

technology = technology[
    [
        "nct_id",
        "technology_score"
    ]
].drop_duplicates()

# =====================================================
# MERGE EVERYTHING
# =====================================================

master = phase.merge(
    enrollment,
    on="nct_id",
    how="left"
)

master = master.merge(
    indication,
    on="nct_id",
    how="left"
)

master = master.merge(
    technology,
    on="nct_id",
    how="left"
)

# =====================================================
# HANDLE MISSING VALUES
# =====================================================

score_cols = [
    "phase_score",
    "enrollment_score",
    "indication_score",
    "technology_score"
]

master[score_cols] = (
    master[score_cols]
    .fillna(master[score_cols].mean())
)

# =====================================================
# MODEL 1
# EQUAL WEIGHTS
# =====================================================

master["success_equal"] = (

      0.25 * master["phase_score"]
    + 0.25 * master["indication_score"]
    + 0.25 * master["technology_score"]
    + 0.25 * master["enrollment_score"]

)

# =====================================================
# MODEL 2
# BIOLOGY FOCUSED
# =====================================================

master["success_biology"] = (

      0.40 * master["indication_score"]
    + 0.30 * master["phase_score"]
    + 0.15 * master["technology_score"]
    + 0.15 * master["enrollment_score"]

)

# =====================================================
# MODEL 3
# OPERATIONS FOCUSED
# =====================================================

master["success_operations"] = (

      0.35 * master["enrollment_score"]
    + 0.35 * master["indication_score"]
    + 0.20 * master["technology_score"]
    + 0.10 * master["phase_score"]

)

# =====================================================
# RANKING
# =====================================================

master["rank_equal"] = (
    master["success_equal"]
    .rank(
        ascending=False,
        method="dense"
    )
)

master["rank_biology"] = (
    master["success_biology"]
    .rank(
        ascending=False,
        method="dense"
    )
)

master["rank_operations"] = (
    master["success_operations"]
    .rank(
        ascending=False,
        method="dense"
    )
)

# =====================================================
# SUMMARY
# =====================================================

print("\nMerged Trials:")
print(len(master))

print("\nScore Summary\n")

print(
    master[
        [
            "success_equal",
            "success_biology",
            "success_operations"
        ]
    ].describe()
)

# =====================================================
# SAVE
# =====================================================

master.to_csv(
    "outputs/master_trial_scores.csv",
    index=False
)

print("\nSaved:")
print(
    "outputs/master_trial_scores.csv"
)

# =====================================================
# TOP 20 TRIALS
# =====================================================

print("\nTop Trials (Equal Weight Model)\n")

print(
    master.sort_values(
        "success_equal",
        ascending=False
    )[
        [
            "nct_id",
            "success_equal",
            "success_biology",
            "success_operations"
        ]
    ].head(20)
)

print("\nDone.")