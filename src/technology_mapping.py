# ════════════════════════════════════════════════════════════════════════
# technology_scoring.py
#
# Technology-level success weights for oncology trial scoring pipeline
#
# Sources:
#   Hay et al. 2014 — Nature Biotechnology
#     "Clinical development success rates for investigational drugs"
#     n=7455 candidates, 2003–2011
#
#   Thomas et al. 2016 — Clinical Pharmacology & Therapeutics
#     "Development of a predictive model for clinical success"
#     Oncology-specific; biologics vs small molecule comparison
#
#   Citeline Pharma R&D Annual Review 2022
#     Modality-specific approval rates for newer modalities
#     (CAR-T, ADC, bispecifics, radiopharmaceuticals)
#
#   Drago et al. 2021 — Nature Reviews Drug Discovery
#     ADC clinical landscape; approval trajectory
#
#   Rohaan et al. 2019 — Frontiers in Immunology
#     TIL therapy clinical outcomes review
#
#   Bennett & Swayze 2010 — Annual Review of Pharmacology
#     ASO clinical development landscape
#
#   Harrington et al. 2019 — Nature Medicine
#     Oncolytic virus clinical review
#
#   Sgouros et al. 2020 — Nature Reviews Drug Discovery
#     Radiopharmaceutical therapeutic landscape
# ════════════════════════════════════════════════════════════════════════

import ast
import numpy as np
import pandas as pd


# ────────────────────────────────────────────────────────────────────────
# STEP 1: Raw string → Canonical category
#
# Handles encoding artifacts (e.g. CAR-γδT corrupted to CAR-ÃŽÂ³ÃŽÂ´T),
# whitespace variation, and minor naming differences in the raw data.
# ────────────────────────────────────────────────────────────────────────

TECHNOLOGY_CANONICAL_MAP = {

    # ── CAR-T ────────────────────────────────────────────────────────────
    'Chimeric Antigen Receptor T-Cell Therapy (CAR-T)':         'CAR-T',
    'CAR-T':                                                     'CAR-T',

    # CAR-γδT — encoding artifact variants all map here
    'Chimeric Antigen Receptor Gamma Delta (ÃŽÂ³ÃŽÂ´) T-Cell Therapy (CAR-ÃŽÂ³ÃŽÂ´T)': 'CAR-GammaDelta-T',
    'CAR-γδT':                                                   'CAR-GammaDelta-T',
    'CAR-gdT':                                                   'CAR-GammaDelta-T',

    # ── OTHER CELL THERAPIES ─────────────────────────────────────────────
    'Tumor Inflitrating Lymphocyte Therapy (TIL)':               'TIL Therapy',
    'Tumor Infiltrating Lymphocyte Therapy (TIL)':               'TIL Therapy',  # corrected spelling
    'TIL':                                                       'TIL Therapy',
    'T-Cell Replacement Therapy':                                'T-Cell Replacement Therapy',
    'Cell Therapy':                                              'Cell Therapy (general)',
    'Mesenchymal Stem Cell Therapy (MSCs)':                      'Mesenchymal Stem Cell Therapy',
    'MSC':                                                       'Mesenchymal Stem Cell Therapy',

    # ── ANTIBODY-BASED ───────────────────────────────────────────────────
    'Antibody':                                                  'Antibody',
    'Monoclonal Antibody':                                       'Antibody',
    'Bispecific Antibody':                                       'Bispecific Antibody',
    'Antibody Drug Conjugate (ADC)':                             'Antibody Drug Conjugate (ADC)',
    'ADC':                                                       'Antibody Drug Conjugate (ADC)',
    'Antibody Radiopharmaceutical':                              'Antibody Radiopharmaceutical',

    # ── PROTEIN THERAPIES ────────────────────────────────────────────────
    'Engineered Protein Therapy':                                'Engineered Protein Therapy',
    'Other Protein Therapy':                                     'Other Protein Therapy',
    'Cytokine Fusion Protein (Immunocytokine)':                  'Cytokine Fusion Protein',
    'Immunocytokine':                                            'Cytokine Fusion Protein',
    'Toxin Fusion Protein (Immunotoxin)':                        'Toxin Fusion Protein (Immunotoxin)',
    'Immunotoxin':                                               'Toxin Fusion Protein (Immunotoxin)',

    # ── NUCLEIC ACID / GENE ──────────────────────────────────────────────
    'Gene Therapy':                                              'Gene Therapy',
    'mRNA':                                                      'mRNA',
    'Antisense Oligonucleotide (ASO)':                           'Antisense Oligonucleotide (ASO)',
    'ASO':                                                       'Antisense Oligonucleotide (ASO)',
    'Small Interfering RNA (siRNA)':                             'Small Interfering RNA (siRNA)',
    'siRNA':                                                     'Small Interfering RNA (siRNA)',
    'DNA Oligonucleotide Therapy':                               'DNA Oligonucleotide Therapy',

    # ── SMALL MOLECULE ───────────────────────────────────────────────────
    'Small Molecule':                                            'Small Molecule',
    'Small Molecule Radiopharmaceutical':                        'Small Molecule Radiopharmaceutical',

    # ── RADIOPHARMACEUTICAL ──────────────────────────────────────────────
    'Radiopharmaceutical':                                       'Radiopharmaceutical',
    'Radiopharmaceuticals':                                      'Radiopharmaceutical',  # plural variant
    'Radiopharmaceutical Imaging':                               'Radiopharmaceutical Imaging',
    'Imaging':                                                   'Imaging (diagnostic)',

    # ── VACCINES ─────────────────────────────────────────────────────────
    'Cancer Vaccine':                                            'Cancer Vaccine',
    'Subunit Vaccine':                                           'Subunit Vaccine',
    'Vaccine Adjuvant':                                          'Vaccine Adjuvant',
    'Whole Tumor Cell Vaccine':                                  'Cancer Vaccine',   # collapse to parent

    # ── BIOLOGICS / VIRAL / MICROBIAL ────────────────────────────────────
    'Oncolytic Virus':                                           'Oncolytic Virus',
    'Oncolytic Bacteria':                                        'Oncolytic Bacteria',
    'Live biotherapeutics':                                      'Live Biotherapeutics',
    'Live Biotherapeutics':                                      'Live Biotherapeutics',

    # ── ALTERNATIVE ──────────────────────────────────────────────────────
    'Herbal/Traditional Chinese Medicine':                       'Herbal/TCM',
    'Herbal':                                                    'Herbal/TCM',
    'TCM':                                                       'Herbal/TCM',
}


# ────────────────────────────────────────────────────────────────────────
# STEP 2: Canonical category → Success weight (0.0 – 1.0)
#
# Weights reflect Phase 1 → Approval probability, normalised to 0–1 scale.
# ────────────────────────────────────────────────────────────────────────

TECHNOLOGY_WEIGHTS = {

    # ── CELL THERAPIES ───────────────────────────────────────────────────
    # Citeline 2022: CAR-T ~25–30% approval; highest of all modalities
    # Biomarker-selected (CD19, BCMA); 6 approvals by 2022
    'CAR-T':                              0.90,

    # Citeline 2022: allogeneic advantage (off-the-shelf);
    # γδ T-cells have innate + adaptive activity; fewer approvals than αβ CAR-T
    'CAR-GammaDelta-T':                   0.82,

    # Rohaan et al. 2019 (Front Immunol): lifileucel Phase 2 ORR ~36%
    # FDA approval 2024 (melanoma); solid tumor penetration advantage
    'TIL Therapy':                        0.78,

    # Citeline 2022: TCR-engineered T-cells; NY-ESO-1, MAGE targets
    # Less validated than CAR-T; no approvals as of 2022
    'T-Cell Replacement Therapy':         0.72,

    # Hay 2014 + Citeline 2022: cell-based general catch-all
    # Below specific cell therapies due to heterogeneity
    'Cell Therapy (general)':             0.70,

    # Squillaro et al. 2016; Citeline 2022
    # GVHD utility validated; oncology delivery vehicle; limited approvals
    'Mesenchymal Stem Cell Therapy':      0.38,

    # ── ANTIBODY-BASED ───────────────────────────────────────────────────
    # Drago et al. 2021 (Nat Rev Drug Discov): ADC approvals accelerating
    # ~8 FDA approvals 2019–2022; T-DXd, sacituzumab govitecan
    'Antibody Drug Conjugate (ADC)':      0.78,

    # Citeline 2022: ~18–22% approval; blinatumomab, teclistamab, amivantamab
    'Bispecific Antibody':                0.75,

    # Hay 2014: ~17–20% approval rate; best-documented biologic class
    'Antibody':                           0.72,

    # Sgouros et al. 2020 (Nat Rev Drug Discov) + Citeline 2022
    # lutetium-PSMA-617 (Pluvicto) approval 2022; targeted delivery advantage
    'Antibody Radiopharmaceutical':       0.68,

    # ── PROTEIN THERAPIES ────────────────────────────────────────────────
    # Thomas 2016: biologics outperform small molecules in oncology
    # Fusion proteins, enzymes — heterogeneous class
    'Engineered Protein Therapy':         0.65,

    # Thomas 2016: biologics default; below specific modalities
    'Other Protein Therapy':              0.60,

    # Citeline 2022: IL-2/TNF immunocytokines; NHS-IL12, L19-IL2 in trials
    # Emerging approvals; tumor localization advantage
    'Cytokine Fusion Protein':            0.62,

    # Mathew & Verma 2009; Citeline 2022
    # moxetumomab pasudotox (Lumoxiti) approved 2018; selectivity challenges
    'Toxin Fusion Protein (Immunotoxin)': 0.55,

    # ── NUCLEIC ACID / GENE ──────────────────────────────────────────────
    # Citeline 2022; EMA/FDA approvals: Zolgensma, Luxturna, Breyanzi
    # Manufacturing scale and cost limit broad oncology use
    'Gene Therapy':                       0.62,

    # Citeline 2022: BNT111/mRNA-4157 Phase 2 results positive
    # COVID validation accelerated platform; oncology mRNA still Phase 2 as of 2022
    'mRNA':                               0.60,

    # Bennett & Swayze 2010 (Ann Rev Pharmacol Toxicol)
    # ~6 ASO approvals; liver tropism limits solid tumor utility
    'Antisense Oligonucleotide (ASO)':    0.58,

    # Dana et al. 2017; Citeline 2022
    # Delivery barrier (endosomal escape) major challenge;
    # inclisiran proves concept in liver; oncology still early
    'Small Interfering RNA (siRNA)':      0.55,

    # Citeline 2022: limited oncology approvals; delivery challenges remain
    'DNA Oligonucleotide Therapy':        0.50,

    # ── SMALL MOLECULE ───────────────────────────────────────────────────
    # Hay 2014: ~13–15% Phase 1→approval in oncology
    # Highest volume modality; highest absolute attrition
    'Small Molecule':                     0.50,

    # Citeline 2022: same base literature as radiopharmaceutical
    # Small molecule targeting (e.g. PSMA-617, DOTATATE analogs)
    # Slightly below antibody radiopharmaceutical due to less selectivity
    'Small Molecule Radiopharmaceutical': 0.60,

    # ── RADIOPHARMACEUTICAL ──────────────────────────────────────────────
    # Kratochwil et al. 2019; Sgouros et al. 2020 (Nat Rev Drug Discov)
    # lutetium-DOTATATE (Lutathera) + lutetium-PSMA; growing approval class
    'Radiopharmaceutical':                0.62,

    # Citeline 2022: diagnostic imaging agents
    # Trial "success" has different meaning — detection accuracy not survival
    # Lower weight appropriate for oncology outcome scoring
    'Radiopharmaceutical Imaging':        0.40,

    # Diagnostic agents only; no therapeutic oncology outcome
    'Imaging (diagnostic)':               0.35,

    # ── VACCINES ─────────────────────────────────────────────────────────
    # Hay 2014: ~3–5% approval rate
    # Sipuleucel-T only approved; immunosuppressive TME is core problem
    'Cancer Vaccine':                     0.28,

    # Citeline 2022: protein subunit better than whole-cell
    # but still very low approval rate in oncology
    'Subunit Vaccine':                    0.30,

    # Citeline 2022: rarely standalone; efficacy depends on co-treatment
    'Vaccine Adjuvant':                   0.30,

    # ── BIOLOGICS / VIRAL / MICROBIAL ────────────────────────────────────
    # Harrington et al. 2019 (Nat Med): T-Vec only approved oncolytic virus
    # Combination with IO checkpoints ongoing; local delivery limitation
    'Oncolytic Virus':                    0.52,

    # Citeline 2022: Clostridium novyi, Salmonella strains in Phase 1 only
    # No oncology approvals; very high attrition expected
    'Oncolytic Bacteria':                 0.30,

    # Citeline 2022: microbiome modulation + IO combinations
    # SER-401 and similar in Phase 1/2; no oncology approvals yet
    'Live Biotherapeutics':               0.35,

    # ── ALTERNATIVE ──────────────────────────────────────────────────────
    # Hay 2014 + WHO evidence grading
    # Very low-quality RCT evidence in oncology; high placebo effect confounding
    # Rarely reaches Phase 3 as primary agent
    'Herbal/TCM':                         0.20,

    # ── DEFAULT ──────────────────────────────────────────────────────────
    'Unknown':                            0.40,
}


# ────────────────────────────────────────────────────────────────────────
# STEP 3: Scoring function
# ────────────────────────────────────────────────────────────────────────

def technology_score(row, col='main_technologies'):
    """
    Maps raw technology strings → canonical categories → mean weight.

    Handles:
      - Nested lists [['Antibody'], ['Small Molecule']]
      - Encoding artifacts in CAR-γδT name
      - Plural variants (Radiopharmaceuticals)
      - Deduplication before scoring

    Returns float 0.0–1.0
    """
    techs = row[col]

    if isinstance(techs, str):
        try:
            techs = ast.literal_eval(techs)
        except Exception:
            return TECHNOLOGY_WEIGHTS['Unknown']

    if not techs:
        return TECHNOLOGY_WEIGHTS['Unknown']

    # Flatten nested lists
    flat = []
    for item in techs:
        if isinstance(item, list):
            flat.extend(item)
        else:
            flat.append(item)

    # Clean
    flat = [t.strip() for t in flat if t and t.strip()]

    if not flat:
        return TECHNOLOGY_WEIGHTS['Unknown']

    # Map to canonical, then deduplicate
    canonical = list(set(
        TECHNOLOGY_CANONICAL_MAP.get(t, 'Unknown')
        for t in flat
    ))

    # Score each canonical category
    scores = [TECHNOLOGY_WEIGHTS.get(c, TECHNOLOGY_WEIGHTS['Unknown'])
              for c in canonical]

    return round(float(np.mean(scores)), 3)


# ────────────────────────────────────────────────────────────────────────
# STEP 4: Apply to dataframe + audit unknown mappings
# ────────────────────────────────────────────────────────────────────────

def apply_technology_scoring(df, col='main_technologies'):
    df['tech_score'] = df.apply(technology_score, axis=1, col=col)
    return df


def audit_unmapped_technologies(df, col='main_technologies'):
    """
    Prints any technology strings not in TECHNOLOGY_CANONICAL_MAP.
    Run this after apply_technology_scoring to catch new raw values.
    """
    unmapped = set()
    for val in df[col].dropna():
        if isinstance(val, str):
            try:
                val = ast.literal_eval(val)
            except Exception:
                continue
        flat = []
        for item in val:
            if isinstance(item, list):
                flat.extend(item)
            else:
                flat.append(item)
        for t in flat:
            if t and t.strip() not in TECHNOLOGY_CANONICAL_MAP:
                unmapped.add(t.strip())

    if unmapped:
        print("⚠️  Unmapped technology strings:")
        for t in sorted(unmapped):
            print(f"   '{t}'")
    else:
        print("✅  All technology strings mapped successfully.")

    return unmapped