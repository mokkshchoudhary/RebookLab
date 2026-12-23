import { describe, expect, it } from 'vitest'
import type { MetricValue, PairedDifference } from './api-types'
import {
  confusionRowShares,
  countText,
  intervalGeometry,
  isCaseBasedMetric,
  metricText,
  nearestRiskCoveragePoint,
  pickPrimaryComparison,
  primarySentence,
} from './results'

const difference = (overrides: Partial<PairedDifference> = {}): PairedDifference => ({
  metric: 'valid_booking_rate',
  split: 'validation',
  policy: 'mandatory',
  slice: 'all',
  model_a: 'neural',
  model_b: 'rules',
  difference: 0.12,
  ci_low: 0.04,
  ci_high: 0.2,
  cases: 20,
  groups: 20,
  only_a: 5,
  only_b: 2,
  both_wrong: 3,
  small_sample: false,
  ...overrides,
})

describe('results calculations', () => {
  it('picks the primary neural minus rules comparison for the selected split', () => {
    expect(pickPrimaryComparison([difference({ split: 'test_id' }), difference()], 'validation')).toEqual(
      difference(),
    )
  })

  it('writes the four primary comparison outcomes', () => {
    expect(primarySentence(difference())).toContain('more often')
    expect(primarySentence(difference({ difference: -0.12, ci_low: -0.2, ci_high: -0.04 }))).toContain(
      'less often',
    )
    expect(primarySentence(difference({ difference: 0, ci_low: -0.1, ci_high: 0.1 }))).toContain(
      'no clear difference',
    )
    expect(primarySentence(difference({ small_sample: true }))).toBe('The sample is too small to conclude.')
  })

  it('shows every number in its own unit', () => {
    const row = (metric: string, value: number | null) =>
      ({ metric, value, numerator: 8, denominator: 6, small_sample: false }) as MetricValue
    expect(metricText(row('clarifications_per_task', 8 / 6))).toBe('1.33')
    expect(countText(row('clarifications_per_task', 8 / 6))).toBe('6 cases')
    expect(metricText(row('valid_booking_rate_within_1_questions', 0.5))).toBe('50.0%')
    expect(metricText(row('avoidable_extra_minor', 1250))).toBe('£12.50')
    expect(metricText(row('recovery_rate', null))).toBe('not measured')
  })

  it('maps intervals to a shared symmetric axis', () => {
    expect(intervalGeometry(0, -0.5, 0.5, 1)).toEqual({ low: 25, high: 75, value: 50 })
    expect(intervalGeometry(0, null, 0.5, 1)).toBeNull()
  })

  it('selects the stored risk coverage point nearest requested coverage', () => {
    expect(
      nearestRiskCoveragePoint(
        [
          {
            model_id: 'rules',
            split: 'validation',
            calibrated: false,
            ece: null,
            brier: null,
            bins: [],
            risk_coverage: [
              [0.9, 0.8, 0.1],
              [0.7, 1, 0.2],
            ],
          },
        ],
        0.9,
      ),
    ).toEqual({ threshold: 0.9, coverage: 0.8, risk: 0.1 })
  })

  it('normalises confusion rows and distinguishes case metrics from turn metrics', () => {
    expect(
      confusionRowShares([
        [2, 2],
        [0, 0],
      ]),
    ).toEqual([
      [0.5, 0.5],
      [0, 0],
    ])
    expect(isCaseBasedMetric('valid_booking_rate')).toBe(true)
    expect(isCaseBasedMetric('valid_booking_rate_within_1_questions')).toBe(true)
    expect(isCaseBasedMetric('intent_macro_f1')).toBe(false)
  })
})
