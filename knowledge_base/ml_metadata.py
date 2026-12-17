
import json
from pathlib import Path


# =====================================================
# NUTRICARE AI - ML METADATA REPORT LOADER
# RESEARCH USE ONLY
# =====================================================

METADATA_DIR = Path(__file__).resolve().parent / "ml_metadata"

REQUIRED_FILES = (
    "complete_categorical_values.json",
    "preprocessing_summary.json",
    "numeric_feature_statistics.json",
    "numeric_statistics_summary.json",
    "feature_formulas.json",
    "feature_formula_summary.json",
    "feature_units_and_ranges.json",
    "feature_availability_rules.json",
    "historical_feature_calculations.json",
    "output_label_mapping.json",
    "output_verification_summary.json",
    "health_leakage_audit_summary.json",
    "health_feature_availability.json"
)


class MLMetadataError(RuntimeError):
    """Raised when metadata reports are missing or invalid."""
    pass


def load_metadata_file(filename, metadata_dir=None):

    if filename not in REQUIRED_FILES:
        raise MLMetadataError(
            f"Unsupported metadata file: {filename}"
        )

    directory = (
        Path(metadata_dir)
        if metadata_dir is not None
        else METADATA_DIR
    )

    path = directory / filename

    if not path.is_file():
        raise MLMetadataError(
            f"Metadata file not found: {path}"
        )

    try:
        with path.open("r", encoding="utf-8-sig") as file:
            data = json.load(file)

    except (OSError, ValueError) as error:
        raise MLMetadataError(
            f"Unable to load {filename}: {error}"
        ) from error

    if not isinstance(data, dict):
        raise MLMetadataError(
            f"Invalid JSON structure: {filename}"
        )

    if (
        "clinical_use_allowed" in data
        and data["clinical_use_allowed"] is not False
    ):
        raise MLMetadataError(
            f"Unsafe clinical flag: {filename}"
        )

    return data


def load_all_metadata(metadata_dir=None):

    return {
        filename: load_metadata_file(
            filename,
            metadata_dir
        )
        for filename in REQUIRED_FILES
    }


def verify_metadata_files(metadata_dir=None):

    reports = load_all_metadata(metadata_dir)

    return {
        "status": "SUCCESS",
        "reports_loaded": len(reports),
        "expected_reports": len(REQUIRED_FILES),
        "mode": "RESEARCH_ONLY",
        "clinical_use_allowed": False,
        "patient_predictions_allowed": False
    }


if __name__ == "__main__":

    print("=" * 65)
    print("NUTRICARE AI - METADATA REPORT LOADER")
    print("=" * 65)

    reports = load_all_metadata()

    for filename in reports:
        print(f"{filename} - LOADED")

    print("\nFINAL SUMMARY")

    print(
        json.dumps(
            verify_metadata_files(),
            indent=4
        )
    )

    print("\nMETADATA LOADING: PASS")
