"""Shared code for loading drug labels and turning them into prompt text."""

import json
from pathlib import Path

# Order the label sections are shown to the model. This follows the usual
# order of a US prescribing label. Any section not listed is added at the end.
SECTION_ORDER = [
    "boxed_warning",
    "recent_major_changes",
    "indications_and_usage",
    "dosage_and_administration",
    "dosage_forms_and_strengths",
    "contraindications",
    "warnings_and_cautions",
    "warnings",
    "precautions",
    "general_precautions",
    "adverse_reactions",
    "drug_interactions",
    "drug_and_or_laboratory_test_interactions",
    "use_in_specific_populations",
    "pregnancy",
    "teratogenic_effects",
    "risks",
    "labor_and_delivery",
    "nursing_mothers",
    "pediatric_use",
    "geriatric_use",
    "drug_abuse_and_dependence",
    "controlled_substance",
    "abuse",
    "dependence",
    "overdosage",
    "description",
    "clinical_pharmacology",
    "mechanism_of_action",
    "pharmacodynamics",
    "pharmacokinetics",
    "microbiology",
    "pharmacogenomics",
    "nonclinical_toxicology",
    "carcinogenesis_and_mutagenesis_and_impairment_of_fertility",
    "animal_pharmacology_and_or_toxicology",
    "clinical_studies",
    "references",
    "how_supplied",
    "storage_and_handling",
    "information_for_patients",
    "spl_medguide",
    "spl_patient_package_insert",
    "patient_medication_information",
    "instructions_for_use",
    "spl_unclassified_section",
    "package_label_principal_display_panel",
]

# Clearer headings for sections whose field names are hard to read
HEADINGS = {
    "spl_medguide": "MEDICATION GUIDE",
    "spl_patient_package_insert": "PATIENT INFORMATION",
    "spl_unclassified_section": "OTHER INFORMATION",
    "package_label_principal_display_panel": "PACKAGE LABEL",
    "carcinogenesis_and_mutagenesis_and_impairment_of_fertility": (
        "CARCINOGENESIS, MUTAGENESIS, IMPAIRMENT OF FERTILITY"
    ),
}

# Never shown to the model. "openfda" and "spl_product_data_elements" hold
# the structured answers to the level 1 questions, and the rest is metadata.
HIDDEN = {
    "openfda",
    "spl_product_data_elements",
    "spl_indexing_data_elements",
    "set_id",
    "id",
    "version",
    "effective_time",
}


def load_label(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def label_sections(label: dict) -> list[str]:
    """Names of the text sections in a label, in display order."""
    present = [
        key
        for key, value in label.items()
        if key not in HIDDEN
        and not key.endswith("_table")  # these repeat the text as HTML
        and isinstance(value, list)
        and value
    ]
    ordered = [key for key in SECTION_ORDER if key in present]
    others = sorted(key for key in present if key not in SECTION_ORDER)
    return ordered + others


def render_label(label: dict) -> str:
    """Turn a label into the plain text the model sees.

    Each section gets a heading, then its text exactly as openFDA gives it.
    """
    parts = []
    for key in label_sections(label):
        heading = HEADINGS.get(key, key.replace("_", " ").upper())
        text = "\n".join(part.strip() for part in label[key])
        parts.append(f"### {heading}\n{text}")
    return "\n\n".join(parts)
