
import json
from functools import lru_cache

from knowledge_base.ml_metadata import (
    METADATA_DIR,
    REQUIRED_FILES,
    MLMetadataError,
    load_metadata_file,
    load_all_metadata
)

from chatbot.ml_feature_contract import get_expected_features


# =====================================================
# NUTRICARE AI - ML FEATURE METADATA
# STEP 11.8.6
# RESEARCH USE ONLY
# =====================================================

CLINICAL_USE_ALLOWED = False
PATIENT_PREDICTIONS_ALLOWED = False

EXPECTED_MODELS = {
    "food_recommendation": {
        "total": 28,
        "numeric": 17,
        "categorical": 11
    },
    "dietary_compliance": {
        "total": 8,
        "numeric": 8,
        "categorical": 0
    },
    "health_trend": {
        "total": 14,
        "numeric": 13,
        "categorical": 1
    }
}


class MLFeatureMetadata:

    def __init__(self, metadata_dir=None):

        self.metadata_dir = (
            metadata_dir
            if metadata_dir is not None
            else METADATA_DIR
        )

        self.reports = load_all_metadata(
            self.metadata_dir
        )

        self.verify_metadata()

    # -------------------------------------------------
    # REPORT ACCESS
    # -------------------------------------------------

    def load_json(self, filename):

        return load_metadata_file(
            filename,
            self.metadata_dir
        )

    def get_report(self, filename):

        if filename not in self.reports:
            raise MLMetadataError(
                f"Report not loaded: {filename}"
            )

        return self.reports[filename]

    @staticmethod
    def validate_model_name(model_name):

        if model_name not in EXPECTED_MODELS:
            raise MLMetadataError(
                f"Unsupported model: {model_name}"
            )

    def get_model_report(self, filename, model_name):

        self.validate_model_name(model_name)

        try:
            return self.get_report(filename)["models"][model_name]

        except (KeyError, TypeError) as error:
            raise MLMetadataError(
                f"Missing model metadata: {model_name}"
            ) from error

    # -------------------------------------------------
    # FEATURE NAMES
    # -------------------------------------------------

    def get_feature_names(self, model_name):

        self.validate_model_name(model_name)

        return list(
            get_expected_features(model_name)
        )

    # -------------------------------------------------
    # CATEGORICAL FEATURES
    # -------------------------------------------------

    def get_categorical_metadata(self, model_name):

        report = self.get_model_report(
            "complete_categorical_values.json",
            model_name
        )

        return report["categorical_features"]

    def get_categorical_features(self, model_name):

        return list(
            self.get_categorical_metadata(model_name)
        )

    def get_allowed_categories(
        self,
        model_name,
        feature_name
    ):

        metadata = self.get_categorical_metadata(
            model_name
        )

        if feature_name not in metadata:
            raise MLMetadataError(
                f"Unknown categorical feature: {feature_name}"
            )

        return list(
            metadata[feature_name]["accepted_fitted_values"]
        )

    # -------------------------------------------------
    # NUMERIC FEATURES
    # -------------------------------------------------

    def get_numeric_features(self, model_name):

        categorical = set(
            self.get_categorical_features(model_name)
        )

        return [
            feature
            for feature in self.get_feature_names(model_name)
            if feature not in categorical
        ]

    def get_numeric_statistics(self, model_name):

        return self.get_model_report(
            "numeric_feature_statistics.json",
            model_name
        )

    def get_feature_formulas(self, model_name):

        return self.get_model_report(
            "feature_formulas.json",
            model_name
        )

    def get_feature_units_and_ranges(self, model_name):

        return self.get_model_report(
            "feature_units_and_ranges.json",
            model_name
        )

    # -------------------------------------------------
    # OUTPUT DEFINITIONS
    # -------------------------------------------------

    def get_output_definition(self, model_name):

        return self.get_model_report(
            "output_label_mapping.json",
            model_name
        )

    def get_class_mapping(self, model_name):

        definition = self.get_output_definition(
            model_name
        )

        if model_name == "food_recommendation":
            mapping = definition["class_mapping"]

        elif model_name == "health_trend":
            mapping = definition["reverse_label_mapping"]

        else:
            raise MLMetadataError(
                "Regression model has no class mapping"
            )

        return {
            int(key): value
            for key, value in mapping.items()
        }

    def get_compliance_output_range(self):

        definition = self.get_output_definition(
            "dietary_compliance"
        )

        return tuple(
            definition["configured_output_range"]
        )

    # -------------------------------------------------
    # HISTORICAL RULES
    # -------------------------------------------------

    def get_historical_rules(self):

        return self.get_report(
            "historical_feature_calculations.json"
        )

    def get_availability_rules(self):

        return self.get_report(
            "feature_availability_rules.json"
        )

    def get_unresolved_features(self, model_name=None):

        report = self.get_report(
            "feature_formula_summary.json"
        )

        features = report["unresolved_upstream_features"]

        if model_name is None:
            return list(features)

        self.validate_model_name(model_name)

        return [
            item
            for item in features
            if item["model"] == model_name
        ]

    def get_health_leakage_audit(self):

        return self.get_report(
            "health_leakage_audit_summary.json"
        )

    # -------------------------------------------------
    # SAFETY VERIFICATION
    # -------------------------------------------------

    def verify_safety(self):

        required_reports = (
            "preprocessing_summary.json",
            "numeric_statistics_summary.json",
            "output_label_mapping.json",
            "feature_formula_summary.json",
            "health_leakage_audit_summary.json"
        )

        for filename in required_reports:

            report = self.get_report(filename)

            if report.get("clinical_use_allowed") is not False:

                raise MLMetadataError(
                    f"Missing or unsafe clinical flag: {filename}"
                )

        return True

    # -------------------------------------------------
    # METADATA VERIFICATION
    # -------------------------------------------------

    def verify_metadata(self):

        try:
            self.verify_safety()

            preprocessing = self.get_report(
                "preprocessing_summary.json"
            )

            numeric_summary = self.get_report(
                "numeric_statistics_summary.json"
            )

            formula_summary = self.get_report(
                "feature_formula_summary.json"
            )

            if preprocessing["preprocessing_extraction_status"] != "SUCCESS":
                raise MLMetadataError(
                    "Preprocessing extraction failed"
                )

            if preprocessing["models_passed"] != 3:
                raise MLMetadataError(
                    "Model preprocessing verification failed"
                )

            if preprocessing["total_input_features"] != 50:
                raise MLMetadataError(
                    "Incorrect total feature count"
                )

            if numeric_summary["total_numeric_features"] != 38:
                raise MLMetadataError(
                    "Incorrect numeric feature count"
                )

            if numeric_summary["total_median_matches"] != 38:
                raise MLMetadataError(
                    "Numeric median verification failed"
                )

            if numeric_summary["total_median_mismatches"] != 0:
                raise MLMetadataError(
                    "Numeric median mismatch"
                )

            if numeric_summary["total_median_unavailable"] != 0:
                raise MLMetadataError(
                    "Missing median statistics"
                )

            for model_name, expected in EXPECTED_MODELS.items():

                features = self.get_feature_names(model_name)

                numeric = self.get_numeric_features(model_name)

                categorical = self.get_categorical_features(
                    model_name
                )

                if len(features) != expected["total"]:
                    raise MLMetadataError(
                        f"{model_name}: invalid feature count"
                    )

                if len(numeric) != expected["numeric"]:
                    raise MLMetadataError(
                        f"{model_name}: invalid numeric count"
                    )

                if len(categorical) != expected["categorical"]:
                    raise MLMetadataError(
                        f"{model_name}: invalid categorical count"
                    )

                if not set(categorical).issubset(features):
                    raise MLMetadataError(
                        f"{model_name}: unknown categorical feature"
                    )

                model_preprocessing = preprocessing[
                    "model_results"
                ][model_name]

                if model_preprocessing["status"] != "SUCCESS":
                    raise MLMetadataError(
                        f"{model_name}: preprocessing failed"
                    )

                if model_preprocessing["embedded_preprocessing_detected"] is not True:
                    raise MLMetadataError(
                        f"{model_name}: missing preprocessing"
                    )

                if model_preprocessing["scaler_count"] != 0:
                    raise MLMetadataError(
                        f"{model_name}: unexpected scaler"
                    )

                for feature in categorical:

                    details = self.get_categorical_metadata(
                        model_name
                    )[feature]

                    values = self.get_allowed_categories(
                        model_name,
                        feature
                    )

                    if not values:
                        raise MLMetadataError(
                            f"{feature}: empty category list"
                        )

                    if len(values) != details["category_count"]:
                        raise MLMetadataError(
                            f"{feature}: category count mismatch"
                        )

                    if details["verification_status"] != "PASS":
                        raise MLMetadataError(
                            f"{feature}: verification failed"
                        )

            if self.get_class_mapping(
                "food_recommendation"
            ) != {
                0: "not_ordered",
                1: "ordered"
            }:
                raise MLMetadataError(
                    "Food class mapping mismatch"
                )

            if self.get_class_mapping(
                "health_trend"
            ) != {
                0: "declining",
                1: "improving",
                2: "stable"
            }:
                raise MLMetadataError(
                    "Health class mapping mismatch"
                )

            if self.get_compliance_output_range() != (0.0, 1.0):
                raise MLMetadataError(
                    "Compliance output range mismatch"
                )

            audit = self.get_health_leakage_audit()

            if audit["checks_failed"] != 0:
                raise MLMetadataError(
                    "Health temporal audit failed"
                )

            if audit["checks_passed"] != audit["total_checks"]:
                raise MLMetadataError(
                    "Incomplete temporal audit"
                )

            if formula_summary["total_features"] != 50:
                raise MLMetadataError(
                    "Feature formula coverage mismatch"
                )

            if len(self.get_unresolved_features()) != formula_summary[
                "unresolved_upstream_count"
            ]:
                raise MLMetadataError(
                    "Unresolved feature count mismatch"
                )

        except (KeyError, TypeError, ValueError) as error:

            raise MLMetadataError(
                f"Invalid metadata structure: {error}"
            ) from error

        return True

    # -------------------------------------------------
    # FINAL SUMMARY
    # -------------------------------------------------

    def get_summary(self):

        audit = self.get_health_leakage_audit()

        formula_summary = self.get_report(
            "feature_formula_summary.json"
        )

        numeric_summary = self.get_report(
            "numeric_statistics_summary.json"
        )

        return {
            "status": "SUCCESS",
            "mode": "RESEARCH_ONLY",
            "reports_loaded": len(self.reports),
            "models_verified": len(EXPECTED_MODELS),
            "total_features": 50,
            "numeric_features": 38,
            "categorical_features": 12,
            "median_matches": numeric_summary[
                "total_median_matches"
            ],
            "temporal_checks_passed": audit["checks_passed"],
            "temporal_checks_failed": audit["checks_failed"],
            "full_leakage_clearance": audit[
                "full_leakage_clearance"
            ],
            "unresolved_upstream_features": len(
                self.get_unresolved_features()
            ),
            "all_upstream_formulas_verified": formula_summary[
                "all_upstream_formulas_verified"
            ],
            "clinical_use_allowed": False,
            "patient_predictions_allowed": False,
            "prediction_calls_performed": False
        }


# =====================================================
# CACHED METADATA INSTANCE
# =====================================================

@lru_cache(maxsize=1)
def get_ml_metadata():

    return MLFeatureMetadata()


# =====================================================
# STANDALONE VERIFICATION
# =====================================================

if __name__ == "__main__":

    print("=" * 65)
    print("NUTRICARE AI - ML FEATURE METADATA VERIFICATION")
    print("=" * 65)

    metadata = get_ml_metadata()

    for model_name in EXPECTED_MODELS:

        print("\n" + "=" * 65)
        print("MODEL:", model_name.upper())
        print("=" * 65)

        print(
            "Total features:",
            len(metadata.get_feature_names(model_name))
        )

        print(
            "Numeric features:",
            len(metadata.get_numeric_features(model_name))
        )

        print(
            "Categorical features:",
            len(metadata.get_categorical_features(model_name))
        )

        for feature in metadata.get_categorical_features(
            model_name
        ):

            values = metadata.get_allowed_categories(
                model_name,
                feature
            )

            print(f"{feature}: {len(values)} categories")

        print("Verification: PASS")

    print("\nOUTPUT DEFINITIONS")

    print(
        "Food:",
        metadata.get_class_mapping("food_recommendation")
    )

    print(
        "Compliance:",
        metadata.get_compliance_output_range()
    )

    print(
        "Health:",
        metadata.get_class_mapping("health_trend")
    )

    print("\nUNRESOLVED UPSTREAM FEATURES")

    for item in metadata.get_unresolved_features():

        print(
            f"{item['model']} - {item['feature']}"
        )

    print("\nFINAL METADATA SUMMARY")

    print(
        json.dumps(
            metadata.get_summary(),
            indent=4
        )
    )

    print("\nOVERALL METADATA VERIFICATION: PASS")

