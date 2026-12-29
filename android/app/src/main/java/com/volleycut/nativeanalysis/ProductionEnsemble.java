package com.volleycut.nativeanalysis;

/** Agreement values stored in projects and used by the serve gate. */
final class ProductionEnsemble {
    static final String BOTH_MODELS = "both-models";
    static final String ALL_LABELS_V2_ONLY = "all-labels-v2-only";
    static final String PREVIOUS_PRODUCTION_ONLY = "previous-production-only";

    private ProductionEnsemble() {}

    static boolean isValidAgreement(String value) {
        return BOTH_MODELS.equals(value)
                || ALL_LABELS_V2_ONLY.equals(value)
                || PREVIOUS_PRODUCTION_ONLY.equals(value);
    }

    static boolean isDisagreement(String value) {
        return ALL_LABELS_V2_ONLY.equals(value) || PREVIOUS_PRODUCTION_ONLY.equals(value);
    }
}
