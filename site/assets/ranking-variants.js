// Legacy Performance links and metadata select the unchanged Quality of Play.
export function variantFor(entry) {
  return entry.ranking_variant ?? entry.performance_variant ?? "quality_of_play";
}

export function requestedVariant(params) {
  const variant = params.get("variant");
  if (variant) return ["quality_of_record", "quality_of_results"].includes(variant) ? variant : "quality_of_play";
  const snapshot = params.get("snapshot") ?? params.get("slot");
  if (/-(?:priorless|performance)-quality-of-results(?:-v2)?$/.test(snapshot ?? "")) return "quality_of_results";
  return /-(?:priorless|performance)-quality-of-record$/.test(snapshot ?? "") ? "quality_of_record" : "quality_of_play";
}

export function performanceLabel(entry) {
  return { quality_of_play: "Quality of Play", quality_of_record: "Quality of Record", quality_of_results: "Quality of Results" }[variantFor(entry)] ?? "Quality of Play";
}


export function variantRankingLabel(entry) {
  const variant = performanceLabel(entry);
  return entry.ranking_family === "priorless" ? `Priorless ${variant}` : variant;
}

export function priorlessDescription(variant, marginWeight) {
  const evidence = {
    quality_of_play: "scoring margins",
    quality_of_record: "wins and losses",
    quality_of_results: `wins and losses with conditional scoring margins tempered by an exponent of ${marginWeight?.toFixed(2)}`,
  }[variant];
  return `Priorless uses ${evidence} to infer team and opponent quality from current-season games. Every team starts with a uniform rank distribution.`;
}
