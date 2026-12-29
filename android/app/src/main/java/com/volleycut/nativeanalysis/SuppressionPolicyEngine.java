package com.volleycut.nativeanalysis;

import java.util.Comparator;
import java.util.List;

/** Read existing project decisions without generating new suggestions. */
final class SuppressionPolicyEngine {
    enum Policy {
        NONE("none", "No suppression", "none"),
        CONSERVATIVE("conservative", "Conservative", "zero-non-exempt-misses"),
        BALANCED("balanced", "Balanced", "aggressive-intermediate"),
        AGGRESSIVE("aggressive", "Aggressive", "raw-connected");

        final String wireName;
        final String label;
        final String recordedPolicy;

        Policy(String wireName, String label, String recordedPolicy) {
            this.wireName = wireName;
            this.label = label;
            this.recordedPolicy = recordedPolicy;
        }

        static Policy fromWireName(String value) {
            for (Policy policy : values()) if (policy.wireName.equals(value)) return policy;
            return NONE;
        }
    }

    private SuppressionPolicyEngine() {}

    static List<AnalysisTypes.SuppressionSuggestion> active(
            AnalysisTypes.SuppressionAnalysis analysis, Policy policy
    ) {
        if (analysis == null || policy == Policy.NONE) return List.of();
        return analysis.suggestions().stream()
                .filter(item -> item.eligiblePolicyIds().contains(policy.wireName))
                .sorted(Comparator.comparingLong(AnalysisTypes.SuppressionSuggestion::startMs)
                        .thenComparingLong(AnalysisTypes.SuppressionSuggestion::endMs))
                .toList();
    }
}
