import Foundation

/// Agreement values in saved analyses and serving-side evidence.
public enum ProductionEnsemble {
    public static let bothModels = "both-models"
    public static let allLabelsV2Only = "all-labels-v2-only"
    public static let previousProductionOnly = "previous-production-only"

    public static func isValidAgreement(_ value: String?) -> Bool {
        value == bothModels || isDisagreement(value)
    }
    public static func isDisagreement(_ value: String?) -> Bool {
        value == allLabelsV2Only || value == previousProductionOnly
    }
}
