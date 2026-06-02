import pandas as pd
import ast
import os

# ==========================================================
# LOAD DATA
# ==========================================================

df = pd.read_excel("data/oncology_trials.xlsx")

# ==========================================================
# CREATE OUTPUT FOLDER
# ==========================================================

os.makedirs("outputs", exist_ok=True)

# ==========================================================
# SAFE PARSER
# ==========================================================

def safe_eval(x):
    try:
        if isinstance(x, str):
            return ast.literal_eval(x)
        return x
    except:
        return []

# ==========================================================
# PARSE LIST COLUMNS
# ==========================================================

list_cols = [
    "indications",
    "interventions_drugs",
    "drugs_datalake",
    "main_technologies",
    "specific_technologies",
    "target_names",
    "target_abbreviations"
]

for col in list_cols:
    if col in df.columns:
        df[col] = df[col].apply(safe_eval)

# ==========================================================
# DATE CONVERSION
# ==========================================================

date_cols = [
    "start_date",
    "completion_date",
    "primary_completion_date"
]

for col in date_cols:
    if col in df.columns:
        df[col] = pd.to_datetime(
            df[col],
            errors="coerce",
            dayfirst=True
        )

# ==========================================================
# DERIVED VARIABLES
# ==========================================================

phase_map = {
    "EARLY_PHASE1": 0.5,
    "PHASE1": 1,
    "PHASE1/PHASE2": 1.5,
    "PHASE2": 2,
    "PHASE2/PHASE3": 2.5,
    "PHASE3": 3,
    "PHASE4": 4
}

status_map = {
    "COMPLETED": "SUCCESS",
    "TERMINATED": "FAILURE",
    "WITHDRAWN": "FAILURE",
    "RECRUITING": "ONGOING",
    "ACTIVE_NOT_RECRUITING": "ONGOING",
    "NOT_YET_RECRUITING": "ONGOING",
    "ENROLLING_BY_INVITATION": "ONGOING",
    "SUSPENDED": "AMBIGUOUS",
    "UNKNOWN": "AMBIGUOUS"
}

df["phase_num"] = df["phase"].map(phase_map)

df["status_group"] = (
    df["recruitment_status"]
    .map(status_map)
)

df["start_year"] = (
    df["start_date"]
    .dt.year
)

df["trial_duration_days"] = (
    df["completion_date"] -
    df["start_date"]
).dt.days

# ==========================================================
# MAIN TRIAL TABLE
# ==========================================================

trials = df[[
    "ID-datalake",
    "nct_id",
    "brief_title",
    "official_title",
    "phase",
    "phase_num",
    "recruitment_status",
    "status_group",
    "start_date",
    "completion_date",
    "primary_completion_date",
    "start_year",
    "trial_duration_days",
    "enrollment",
    "enrollment_type"
]].copy()

# ==========================================================
# INDICATION TABLE
# ==========================================================

indication_rows = []

for _, row in df.iterrows():

    trial = row["nct_id"]

    for indication in row["indications"]:

        indication_rows.append({
            "nct_id": trial,
            "indication": indication
        })

trial_indications = pd.DataFrame(
    indication_rows
)

# ==========================================================
# DRUG TABLE
# ==========================================================

drug_rows = []

for _, row in df.iterrows():

    trial = row["nct_id"]

    for drug in row["interventions_drugs"]:

        drug_rows.append({
            "nct_id": trial,
            "drug": drug
        })

trial_drugs = pd.DataFrame(
    drug_rows
)

# ==========================================================
# TARGET TABLE
# ==========================================================

target_rows = []

for _, row in df.iterrows():

    trial = row["nct_id"]

    targets = row["target_names"]
    abbrevs = row["target_abbreviations"]

    max_len = max(
        len(targets),
        len(abbrevs)
    )

    for i in range(max_len):

        target_name = (
            targets[i]
            if i < len(targets)
            else None
        )

        target_abbrev = (
            abbrevs[i]
            if i < len(abbrevs)
            else None
        )

        target_rows.append({
            "nct_id": trial,
            "target_name": target_name,
            "target_abbreviation": target_abbrev
        })

trial_targets = pd.DataFrame(
    target_rows
)

# ==========================================================
# TECHNOLOGY TABLE
# ==========================================================

technology_rows = []

for _, row in df.iterrows():

    trial = row["nct_id"]

    main_tech = row["main_technologies"]
    specific_tech = row["specific_technologies"]

    max_len = max(
        len(main_tech),
        len(specific_tech)
    )

    for i in range(max_len):

        main = (
            main_tech[i]
            if i < len(main_tech)
            else None
        )

        specific = (
            specific_tech[i]
            if i < len(specific_tech)
            else None
        )

        technology_rows.append({
            "nct_id": trial,
            "main_technology": main,
            "specific_technology": specific
        })

trial_technologies = pd.DataFrame(
    technology_rows
)

# ==========================================================
# PHASE LOOKUP
# ==========================================================

phase_lookup = pd.DataFrame({
    "phase":
        list(phase_map.keys()),
    "phase_num":
        list(phase_map.values())
})

# ==========================================================
# STATUS LOOKUP
# ==========================================================

status_lookup = pd.DataFrame({
    "recruitment_status":
        list(status_map.keys()),
    "status_group":
        list(status_map.values())
})

# ==========================================================
# SAVE FILES
# ==========================================================

trials.to_csv(
    "outputs/trials.csv",
    index=False
)

trial_indications.to_csv(
    "outputs/trial_indications.csv",
    index=False
)

trial_drugs.to_csv(
    "outputs/trial_drugs.csv",
    index=False
)

trial_targets.to_csv(
    "outputs/trial_targets.csv",
    index=False
)

trial_technologies.to_csv(
    "outputs/trial_technologies.csv",
    index=False
)

phase_lookup.to_csv(
    "outputs/phase_lookup.csv",
    index=False
)

status_lookup.to_csv(
    "outputs/status_lookup.csv",
    index=False
)

# ==========================================================
# SUMMARY
# ==========================================================

print("\nFiles generated:\n")

print("trials.csv")
print("trial_indications.csv")
print("trial_drugs.csv")
print("trial_targets.csv")
print("trial_technologies.csv")
print("phase_lookup.csv")
print("status_lookup.csv")

print("\nRows created:")
print("Trials:", len(trials))
print("Indications:", len(trial_indications))
print("Drugs:", len(trial_drugs))
print("Targets:", len(trial_targets))
print("Technologies:", len(trial_technologies))