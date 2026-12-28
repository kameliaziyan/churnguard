import type { RiskLevel } from "../types";

const ICONS: Record<RiskLevel, string> = { high: "▲", medium: "◆", low: "●" };

/** Icon and text carry the meaning too, so it does not depend on seeing the colour. */
export function RiskBadge({ level, score }: { level: RiskLevel; score: number }) {
  return (
    <span className={`badge risk-${level}`}>
      <span className="badge-icon" aria-hidden="true">
        {ICONS[level]}
      </span>
      {level} {score.toFixed(2)}
    </span>
  );
}
