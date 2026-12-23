import { describe, expect, it } from 'vitest'
import type { AgentTurn } from './api-types'
import { compareTurns } from './divergence'

const turn = (overrides: Partial<AgentTurn> = {}): AgentTurn => ({
  turn_index: 0,
  utterance: 'Hello',
  source: 'text',
  prediction: null,
  interventions: [],
  state: { slots: {}, revision: 0, unresolved: [], withdrawn: false },
  diff: [],
  action: 'propose',
  reason_codes: [],
  options: [],
  binding: [],
  quote: null,
  quote_label: 'B',
  withdrawn_labels: [],
  failed_attempts: [],
  tool_events: [],
  reply: 'Offer B',
  predictor_ms: 0,
  total_ms: 0,
  ...overrides,
})

describe('turn divergence', () => {
  it('finds same, action, offer, constraint and early end differences', () => {
    const base = turn()
    expect(compareTurns(base, turn()).kind).toBe('same')
    expect(compareTurns(base, turn({ action: 'clarify' })).kind).toBe('action')
    expect(compareTurns(base, turn({ quote_label: 'D' })).kind).toBe('offer')
    expect(
      compareTurns(
        base,
        turn({ state: { ...base.state, slots: { arrival_deadline: { value: '17:30', turn_index: 1 } } } }),
      ).kind,
    ).toBe('constraint')
    const destination = (turn_index: number) =>
      turn({ state: { ...base.state, slots: { destination: { value: 'BAYFORD', turn_index } } } })
    expect(compareTurns(destination(-1), destination(0)).kind).toBe('same')
    expect(compareTurns(base, undefined).kind).toBe('ended')
  })
})
