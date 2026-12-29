// Wire format and review helpers for saved projects.
export const SUPPRESSION_POLICY_CONTRACT_VERSION = 1 as const;

export const SUPPRESSION_POLICY_IDS = [
  "none",
  "conservative",
  "balanced",
  "aggressive",
] as const;

export type SuppressionPolicyId = (typeof SUPPRESSION_POLICY_IDS)[number];
export type ActiveSuppressionPolicyId = Exclude<SuppressionPolicyId, "none">;

export type SuppressionSuggestion = {
  id: string;
  logicalId: string;
  suppressionEventId: string;
  start: number;
  end: number;
  score: number;
  sourceProductionIds: string[];
  eligiblePolicyIds: ActiveSuppressionPolicyId[];
};

export function suggestionsForPolicy(
  suggestions: readonly SuppressionSuggestion[],
  policy: SuppressionPolicyId,
): SuppressionSuggestion[] {
  if (policy === "none") return [];
  return suggestions.filter((suggestion) =>
    suggestion.eligiblePolicyIds.includes(policy)
  );
}
