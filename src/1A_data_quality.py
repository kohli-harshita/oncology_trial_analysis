import pandas as pd
import numpy as np
import ast
import json

# ==========================================================
# PART 1A - DATA INGESTION & PROFILING
# ==========================================================

print("=" * 60)
print("LOADING DATA")
print("=" * 60)

df = pd.read_excel("data/oncology_trials.xlsx")

initial_col_count = df.shape[1]

print(f"Rows: {df.shape[0]}")
print(f"Columns: {df.shape[1]}")
print("\nColumns found:")
print(df.columns.tolist())

# ==========================================================
# SAFE HELPERS
# ==========================================================

def safe_eval(x):
    try:
        if isinstance(x, str):
            return ast.literal_eval(x)
        return x
    except:
        return x

def safe_nunique(series):
    try:
        return series.nunique(dropna=True)
    except TypeError:
        return series.astype(str).nunique(dropna=True)

def has_internal_duplicates(x):

    if not isinstance(x, list):
        return False

    try:
        return len(x) != len(set(map(str, x)))
    except:
        return False

# ==========================================================
# PARSE LIST COLUMNS
# ==========================================================

list_cols = [
    'indications',
    'interventions_drugs',
    'drugs_datalake',
    'main_technologies',
    'specific_technologies',
    'target_names',
    'target_abbreviations'
]

for col in list_cols:
    if col in df.columns:
        df[col] = df[col].apply(safe_eval)

# ==========================================================
# 1. FIELD COMPLETENESS
# ==========================================================

print("\n" + "=" * 60)
print("FIELD COMPLETENESS")
print("=" * 60)

completeness_report = pd.DataFrame({
    "column": df.columns,
    "dtype": df.dtypes.astype(str),
    "null_count": df.isna().sum(),
    "completeness_pct":
        round((1 - df.isna().mean()) * 100, 2),
    "cardinality":
        [safe_nunique(df[col])
         for col in df.columns]
})

print(completeness_report)

# ==========================================================
# 2. EMPTY LIST DETECTION
# ==========================================================

print("\n" + "=" * 60)
print("EMPTY LIST CHECK")
print("=" * 60)

empty_list_report = []

for col in list_cols:

    if col not in df.columns:
        continue

    empty_count = df[col].apply(
        lambda x:
        isinstance(x, list)
        and (
            len(x) == 0
            or x == [[]]
        )
    ).sum()

    empty_list_report.append({
        "column": col,
        "empty_lists": int(empty_count)
    })

empty_list_report = pd.DataFrame(empty_list_report)

print(empty_list_report)

# ==========================================================
# 3. CARDINALITY REPORT
# ==========================================================

print("\n" + "=" * 60)
print("CARDINALITY")
print("=" * 60)

cardinality_report = pd.DataFrame({
    "column": df.columns,
    "unique_values":
        [safe_nunique(df[col])
         for col in df.columns]
})

print(
    cardinality_report
    .sort_values("unique_values",
                 ascending=False)
)

# ==========================================================
# 4. CAPITALIZATION ISSUES
# ==========================================================

print("\n" + "=" * 60)
print("CAPITALIZATION CHECK")
print("=" * 60)

check_cols = [
    'phase',
    'recruitment_status',
    'enrollment_type'
]

capitalization_results = {}

for col in check_cols:

    if col not in df.columns:
        continue

    values = df[col].dropna().astype(str)

    capitalization_results[col] = {
        "actual_unique":
            values.nunique(),
        "lower_unique":
            values.str.lower().nunique(),
        "possible_issue":
            values.nunique()
            != values.str.lower().nunique()
    }

print(capitalization_results)

# ==========================================================
# CONTROLLED VOCABULARY REVIEW
# ==========================================================

print("\n" + "=" * 60)
print("PHASE VALUES")
print("=" * 60)

if "phase" in df.columns:
    print(df["phase"].value_counts(dropna=False))

print("\n" + "=" * 60)
print("RECRUITMENT STATUS VALUES")
print("=" * 60)

if "recruitment_status" in df.columns:
    print(df["recruitment_status"].value_counts(dropna=False))
# ==========================================================
# 5. WHITESPACE ISSUES
# ==========================================================

print("\n" + "=" * 60)
print("WHITESPACE CHECK")
print("=" * 60)

for col in check_cols:

    if col not in df.columns:
        continue

    leading_spaces = (
        df[col]
        .astype(str)
        .str.startswith(" ")
        .sum()
    )

    trailing_spaces = (
        df[col]
        .astype(str)
        .str.endswith(" ")
        .sum()
    )

    print(
        f"{col}: "
        f"leading={leading_spaces}, "
        f"trailing={trailing_spaces}"
    )

# ==========================================================
# 6. ENCODING ISSUES
# ==========================================================

print("\n" + "=" * 60)
print("ENCODING CHECK")
print("=" * 60)

problem_chars = [
    "Î",
    "Â",
    "ï",
    "�"
]

encoding_issues = []

for col in df.columns:

    if df[col].dtype != "object":
        continue

    mask = df[col].astype(str).apply(
        lambda x:
        any(c in x for c in problem_chars)
    )

    count = mask.sum()

    if count > 0:

        encoding_issues.append({
            "column": col,
            "problem_rows": int(count)
        })

encoding_report = pd.DataFrame(encoding_issues)

print(encoding_report)

# ==========================================================
# 7. DATE VALIDATION
# ==========================================================

print("\n" + "=" * 60)
print("DATE VALIDATION")
print("=" * 60)

date_cols = [
    'start_date',
    'completion_date',
    'primary_completion_date'
]

date_report = []

for col in date_cols:

    if col not in df.columns:
        continue

    parsed = pd.to_datetime(
        df[col],
        dayfirst=True,
        errors='coerce'
    )

    invalid_dates = parsed.isna().sum()

    slash_separator = (
        df[col]
        .astype(str)
        .str.contains("/")
        .sum()
    )

    date_report.append({
        "column": col,
        "invalid_dates":
            int(invalid_dates),
        "slash_separator_rows":
            int(slash_separator)
    })

    df[col] = parsed

date_report = pd.DataFrame(date_report)

print(date_report)

# ==========================================================
# 8. DATE CONSISTENCY
# ==========================================================

print("\n" + "=" * 60)
print("DATE CONSISTENCY")
print("=" * 60)

if (
    "start_date" in df.columns and
    "completion_date" in df.columns
):

    bad_dates = (
        df["completion_date"] <
        df["start_date"]
    )

    print(
        "Completion before start:",
        int(bad_dates.sum())
    )

# ==========================================================
# 9. DUPLICATE IDS
# ==========================================================

print("\n" + "=" * 60)
print("DUPLICATE IDS")
print("=" * 60)

dup_nct = (
    df["nct_id"].duplicated().sum()
    if "nct_id" in df.columns
    else 0
)

dup_dl = (
    df["ID-datalake"].duplicated().sum()
    if "ID-datalake" in df.columns
    else 0
)

print("Duplicate NCT IDs:", dup_nct)
print("Duplicate Datalake IDs:", dup_dl)

# ==========================================================
# 10. INTERNAL DUPLICATE INDICATIONS
# ==========================================================

print("\n" + "=" * 60)
print("INTERNAL DUPLICATES")
print("=" * 60)

if "indications" in df.columns:

    df["indication_has_dupes"] = (
        df["indications"]
        .apply(has_internal_duplicates)
    )

    duplicate_indications = (
        df["indication_has_dupes"]
        .sum()
    )

else:

    duplicate_indications = 0

print(
    "Rows with duplicate indications:",
    duplicate_indications
)

# ==========================================================
# 11. LIST LENGTH MISMATCH
# ==========================================================

print("\n" + "=" * 60)
print("LIST LENGTH CHECK")
print("=" * 60)

if (
    "interventions_drugs" in df.columns and
    "main_technologies" in df.columns
):

    df["drug_count"] = (
        df["interventions_drugs"]
        .apply(
            lambda x:
            len(x)
            if isinstance(x, list)
            else 0
        )
    )

    df["tech_count"] = (
        df["main_technologies"]
        .apply(
            lambda x:
            len(x)
            if isinstance(x, list)
            else 0
        )
    )

    mismatch_count = (
        df["drug_count"]
        != df["tech_count"]
    ).sum()

else:

    mismatch_count = 0

print(
    "Drug/Technology mismatches:",
    mismatch_count
)

# ==========================================================
# 12. ENROLLMENT CHECK
# ==========================================================

print("\n" + "=" * 60)
print("ENROLLMENT CHECK")
print("=" * 60)

if "enrollment" in df.columns:

    zero_enrollment = (
        df["enrollment"] <= 0
    ).sum()

else:

    zero_enrollment = 0

print(
    "Zero enrollment rows:",
    zero_enrollment
)

# ==========================================================
# 13. FINAL SUMMARY
# ==========================================================

report = {

    "total_rows":
        int(len(df)),

    "original_columns":
        int(initial_col_count),

    "final_columns_after_processing":
        int(len(df.columns)),

    "duplicate_nct_ids":
        int(dup_nct),

    "duplicate_datalake_ids":
        int(dup_dl),

    "zero_enrollment_rows":
        int(zero_enrollment),

    "duplicate_indications":
        int(duplicate_indications),

    "drug_tech_mismatches":
        int(mismatch_count)
}

# ==========================================================
# SAVE OUTPUTS
# ==========================================================

completeness_report.to_csv(
    "data_quality_report.csv",
    index=False
)

cardinality_report.to_csv(
    "cardinality_report.csv",
    index=False
)

empty_list_report.to_csv(
    "empty_list_report.csv",
    index=False
)

print("\nSaved reports:")
print("- data_quality_report.csv")
print("- cardinality_report.csv")
print("- empty_list_report.csv")