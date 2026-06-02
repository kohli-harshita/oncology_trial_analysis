import pandas as pd

trial_indications = pd.read_csv(
    "outputs/trial_indications_scored.csv"
)

indication_summary = (
    trial_indications
    .groupby("nct_id", as_index=False)
    .agg(
        indication_score=("indication_score", "max"),
        n_indications=("indication", "nunique")
    )
)

indication_summary.to_csv(
    "outputs/trial_indication_summary.csv",
    index=False
)

print(indication_summary.head())