import { describe, expect, it } from 'vitest'
import type { CaseReplay, WorldSnapshot } from './api-types'
import { changedSeats, parseReviewFile, readMeantRows, verdictSentence } from './cases'

const snapshot = (id: string, seats: number): WorldSnapshot => ({
  now: 480,
  world_version: 1,
  airports: [],
  legs: [
    {
      id,
      origin: 'A',
      destination: 'B',
      departs: 600,
      arrives: 700,
      fare_extra_minor: 0,
      seats,
      status: 'active',
      version: 1,
    },
  ],
  bookings: [],
  quotes: [],
  replacements: [],
  operations: [],
  actions: [],
})

describe('case review helpers', () => {
  it('merges predicted and meant changes and marks differences', () => {
    const rows = readMeantRows(
      {
        intent: 'revise',
        decision: 'none',
        unresolved: [],
        changes: [
          {
            slot: 'arrival_deadline',
            operation: 'set',
            value: '18:00',
            comparison: 'inclusive',
          },
        ],
      },
      {
        intent: 'revise',
        decision: 'none',
        unresolved: [],
        changes: [
          {
            slot: 'arrival_deadline',
            operation: 'set',
            value: '17:30',
            comparison: 'inclusive',
          },
        ],
      },
    )
    expect(rows).toHaveLength(1)
    expect(rows[0].differs).toBe(true)
  })

  it('lists seat changes between snapshots', () => {
    expect(changedSeats(snapshot('LEG-A', 4), snapshot('LEG-A', 2))).toEqual([
      { id: 'LEG-A', before: 4, after: 2 },
    ])
  })

  it('validates JSONL cases and reports the source line', () => {
    const result = parseReviewFile(
      '{"id":"ok","title":"Good","booking":{"origin":"A","destination":"B","party_size":2},"airports":[],"turns":[{"utterance":"By 17:30","gold":{"intent":"request","changes":[{"slot":"arrival_deadline","operation":"set","value":"17:30","evidence":"17:30"}]}}]}\n{bad',
    )
    expect(result.cases).toHaveLength(1)
    expect(result.problems).toEqual(['Line 2: not valid JSON.'])
    expect(result.cases[0].turns[0].gold.changes[0].evidence).toEqual({
      start: 3,
      end: 8,
      text: '17:30',
    })
  })

  it('describes the final checker outcome in words', () => {
    const replay = {
      goal_stages: [{ origin: 'A', destination: 'B', party_size: 2 }],
      result: { booked: false, final_action: 'unresolved', failures: ['no_booking'] },
    } as CaseReplay
    expect(verdictSentence(replay)).toContain('no booking')
  })
})
