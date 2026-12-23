import type { MetricValue, PairedDifference, Reliability } from './api-types'
import { percent, pounds } from './format'

/** One stored number, by what it measures. */
export const find = (
  rows: MetricValue[],
  wanted: { model: string; metric: string; policy?: string; slice?: string; split?: string },
) =>
  rows.find(
    (row) =>
      row.model_id === wanted.model &&
      row.metric === wanted.metric &&
      row.policy === (wanted.policy ?? 'mandatory') &&
      row.slice === (wanted.slice ?? 'all') &&
      (wanted.split === undefined || row.split === wanted.split),
  )

const isShare = (metric: string) => /_(rate|f1|accuracy|recall|exact)(_|$)/.test(metric)

const amount = (metric: string, value: number) => {
  if (metric.endsWith('_minor')) return pounds(Math.round(value))
  return isShare(metric) ? percent(value) : value.toFixed(2)
}

/** A stored value in its own unit: a share, an amount of money or an average count. */
export const metricText = ({ metric, value }: MetricValue) =>
  value === null ? 'not measured' : amount(metric, value)

export const intervalText = ({ metric, ci_low, ci_high }: MetricValue) =>
  ci_low === null || ci_high === null
    ? 'not measured'
    : `${amount(metric, ci_low)} to ${amount(metric, ci_high)}`

export const countText = (row: MetricValue) =>
  (isShare(row.metric) && !row.metric.endsWith('_f1')
    ? `${row.numerator} of ${row.denominator}`
    : `${row.denominator} cases`) + (row.small_sample ? ', small sample' : '')

export type PrimaryComparison = PairedDifference | undefined
export type IntervalPosition = { low: number; high: number; value: number }
export type RiskPoint = { threshold: number; coverage: number; risk: number }

export function pickPrimaryComparison(differences: PairedDifference[], split: string): PrimaryComparison {
  return differences.find(
    (row) =>
      row.metric === 'valid_booking_rate' &&
      row.model_a === 'neural' &&
      row.model_b === 'rules' &&
      row.split === split &&
      row.policy === 'mandatory' &&
      row.slice === 'all',
  )
}

export function primarySentence(row: PrimaryComparison): string {
  if (!row || row.difference === null) return 'The primary comparison is not measured.'
  if (row.small_sample) return 'The sample is too small to conclude.'
  const diff = row.difference
  const amount = `${Math.abs(diff * 100).toFixed(1)} percentage points`
  const interval =
    row.ci_low === null || row.ci_high === null
      ? 'the interval was not measured'
      : `the 95% interval is ${formatPoints(row.ci_low)} to ${formatPoints(row.ci_high)}`
  const excludesZero = row.ci_low !== null && row.ci_high !== null && (row.ci_low > 0 || row.ci_high < 0)
  const evidence = excludesZero ? 'the interval excludes zero' : 'no clear difference'
  if (diff > 0)
    return `Neural books validly more often than rules by ${amount}; ${interval}, and ${evidence}.`
  if (diff < 0)
    return `Neural books validly less often than rules by ${amount}; ${interval}, and ${evidence}.`
  return `Neural and rules have the same valid booking rate; ${interval}, and ${evidence}.`
}

function formatPoints(value: number) {
  const points = value * 100
  return `${points > 0 ? '+' : points < 0 ? '−' : ''}${Math.abs(points).toFixed(1)} points`
}

export function intervalGeometry(
  value: number,
  low: number | null,
  high: number | null,
  maxAbs: number,
): IntervalPosition | null {
  if (low === null || high === null || maxAbs <= 0) return null
  const position = (point: number) => Math.max(0, Math.min(100, ((point + maxAbs) / (2 * maxAbs)) * 100))
  return { low: position(low), high: position(high), value: position(value) }
}

export function nearestRiskCoveragePoint(rows: Reliability[], coverage: number): RiskPoint | undefined {
  return rows
    .flatMap((row) =>
      row.risk_coverage.map(([threshold, pointCoverage, risk]) => ({
        threshold,
        coverage: pointCoverage,
        risk,
      })),
    )
    .reduce<RiskPoint | undefined>(
      (closest, point) =>
        !closest || Math.abs(point.coverage - coverage) < Math.abs(closest.coverage - coverage)
          ? point
          : closest,
      undefined,
    )
}

export function confusionRowShares(counts: number[][]): number[][] {
  return counts.map((row) => {
    const total = row.reduce((sum, count) => sum + count, 0)
    return row.map((count) => (total ? count / total : 0))
  })
}

const CASE_METRIC_NAMES = new Set([
  'valid_booking_rate',
  'correct_abstention_rate',
  'correct_handoff_rate',
  'false_confirmation_rate',
  'unauthorised_booking_rate',
  'stale_approval_rate',
  'constraint_violation_rate',
  'duplicate_write_rate',
  'inventory_error_rate',
  'recovery_rate',
  'best_route_rate',
  'avoidable_extra_minor',
  'extra_stops',
  'clarifications_per_task',
  'unnecessary_clarification_rate',
  'useful_clarification_rate',
  'passenger_turns',
  'tool_calls',
  'interventions_per_task',
  'counterfactual_pair_rate',
])

export function isCaseBasedMetric(metric: string | MetricValue): boolean {
  const name = typeof metric === 'string' ? metric : metric.metric
  return CASE_METRIC_NAMES.has(name) || name.startsWith('valid_booking_rate_within_')
}
