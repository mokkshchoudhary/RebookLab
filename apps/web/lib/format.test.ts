import { describe, expect, it } from 'vitest'
import type { OptionView } from './api-types'
import { pieces } from './evidence'
import { changed, clock, duration, percent, points, pounds, rejectionText, slotText } from './format'
import { timeScale } from './timeline'

describe('wording', () => {
  it('writes times, durations and money', () => {
    expect([clock(5), clock(1050)]).toEqual(['00:05', '17:30'])
    expect([duration(45), duration(120), duration(135)]).toEqual(['45 min', '2 h', '2 h 15 min'])
    expect([pounds(7500), pounds(1250), pounds(5)]).toEqual(['£75', '£12.50', '£0.05'])
  })

  it('names a missing measurement and keeps the sign of a difference', () => {
    expect([percent(0), percent(null), percent(0.9745)]).toEqual(['0.0%', 'not measured', '97.5%'])
    expect([points(0.021), points(-0.03), points(0), points(undefined)]).toEqual([
      '+2.1',
      '−3.0',
      '0.0',
      'not measured',
    ])
  })

  it('gives the numbers behind a rejection', () => {
    expect(rejectionText({ code: 'too_few_seats', actual: 1, limit: 2, leg_id: 'RL101' })).toBe(
      '1 seat left, needs 2',
    )
    expect(rejectionText({ code: 'arrives_too_late', actual: 1100, limit: 1080, leg_id: null })).toBe(
      'Arrives 18:20, limit 18:00',
    )
  })

  it('tells each from in total and required from preferred', () => {
    const value = { comparison: null, modality: null, basis: null, turn_index: 0 }
    expect(slotText('max_extra_minor', { ...value, value: 4500, basis: 'person' }, [])).toBe('£45 each')
    expect(slotText('max_extra_minor', { ...value, value: 4500, basis: 'party' }, [])).toBe('£45 in total')
    expect(slotText('nonstop', { ...value, value: true, modality: 'soft' }, [])).toBe('Preferred')
    expect(slotText('arrival_deadline', { ...value, value: '18:00', comparison: 'exclusive' }, [])).toBe(
      '18:00, not at that minute',
    )
  })

  it('sees a change of wording strength but not of turn', () => {
    const before = {
      value: '18:00',
      comparison: 'inclusive' as const,
      basis: null,
      modality: null,
      turn_index: 0,
    }
    expect(changed({ slot: 'arrival_deadline', before, after: { ...before, turn_index: 3 } })).toBe(false)
    expect(changed({ slot: 'arrival_deadline', before, after: { ...before, comparison: 'exclusive' } })).toBe(
      true,
    )
  })
})

describe('evidence', () => {
  const span = (start: number, end: number, name: string) => ({ evidence: { start, end, text: '' }, name })

  it('cuts overlapping spans and loses no text', () => {
    const found = pieces('by 6 pm for £60', [span(3, 7, 'time'), span(5, 11, 'other')])
    expect(found.map((piece) => piece.text).join('')).toBe('by 6 pm for £60')
    expect(found.find((piece) => piece.text === 'pm')?.names).toEqual(['time', 'other'])
  })

  it('counts code points like the server and drops impossible spans', () => {
    expect(pieces('🙂 6 pm', [span(2, 6, 'time')])[1]).toEqual({ text: '6 pm', names: ['time'] })
    expect(pieces('short', [span(2, 99, 'time')])).toEqual([{ text: 'short', names: [] }])
  })
})

describe('time scale', () => {
  const option = (departs: number, arrives: number) =>
    ({ itinerary: { legs: [{ departs, arrives }] } }) as unknown as OptionView

  it('covers options and limits in whole hours', () => {
    const scale = timeScale([option(765, 860), option(1010, 1100)], [1050, null])
    expect([scale?.from, scale?.to]).toEqual([720, 1140])
    expect(scale?.x(720)).toBe(0)
    expect(scale?.x(1140)).toBe(100)
  })

  it('has nothing to draw without options', () => {
    expect(timeScale([], [1050])).toBeNull()
  })
})
