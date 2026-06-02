Oncology Trial Analysis Project
===============================

SRC FILES
---------

1A_data_quality.py
- Performs data quality checks on the raw dataset.
- Generates quality reports.

1B_schema_design.py
- Creates normalized trial tables.
- Splits indications, technologies, drugs and targets into separate files.

indication_mapping.py
- Maps cancer indications to canonical disease categories.
- Assigns literature-based indication scores.

1C_feature_engineering.py
- Applies indication mapping and scoring.
- Creates trial_indications_scored.csv.

1C2_indication_summary.py
- Converts multiple indications per trial into one trial-level indication score.

technology_mapping.py
- Maps technologies (Antibody, CAR-T, ADC, etc.) to literature-based scores.

1D_technology_feature_engineering.py
- Applies technology scoring.
- Creates trial_technology_summary.csv.

phase_mapping.py
- Stores literature-derived oncology phase success probabilities.

1E_phase_feature_engineering.py
- Assigns phase scores to trials.

enrollment_mapping.py
- Stores target enrollment values for each trial phase.

1F_enrollment_feature_engineering.py
- Calculates enrollment scores based on actual vs target enrollment.

2A_success_score_modeling.py
- Merges all feature scores.
- Creates final success score models and sensitivity analysis.

OUTPUT FILES
------------

trials.csv
- Main trial dataset.

trial_indications.csv
- Trial-indication relationships.

trial_technologies.csv
- Trial-technology relationships.

trial_targets.csv
- Trial-target relationships.

trial_drugs.csv
- Trial-drug relationships.

trial_indications_scored.csv
- Indication-level scores.

trial_indication_summary.csv
- One indication score per trial.

trial_technologies_scored.csv
- Technology-level scores.

trial_technology_summary.csv
- One technology score per trial.

trials_phase_scored.csv
- Phase-based success scores.

trials_enrollment_scored.csv
- Enrollment adequacy scores.

master_trial_scores.csv
- Final merged dataset containing:
  - phase_score
  - indication_score
  - technology_score
  - enrollment_score
  - success_equal
  - success_biology
  - success_operations

REPORT FILES
------------

data_quality_report.csv
- Missing values and completeness report.

cardinality_report.csv
- Unique value counts for columns.

empty_list_report.csv
- Columns containing empty lists.

UNMAPPED FILES
--------------

unmapped_indications.csv
- Indications not found in mapping.

unmapped_technologies.csv
- Technologies not found in mapping.

unmapped_phases.csv
- Phases not found in mapping.

unmapped_enrollment_phases.csv
- Enrollment phases not found in mapping.
