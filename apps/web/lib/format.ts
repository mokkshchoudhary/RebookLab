import type { Airport, Rejection, Slot, SlotDiff, SlotValue } from './api-types'

export const clock = (minute: number) =>
  `${String(Math.floor(minute / 60)).padStart(2, '0')}:${String(minute % 60).padStart(2, '0')}`

/** "17:30" to minutes after midnight. */
export const minuteOf = (time: string) => Number(time.slice(0, 2)) * 60 + Number(time.slice(3, 5))

export const pounds = (pence: number) =>
  pence % 100 === 0 ? `£${pence / 100}` : `£${(pence / 100).toFixed(2)}`

export const duration = (minutes: number) => {
  const hours = Math.floor(minutes / 60)
  const rest = minutes % 60
  if (!hours) return `${rest} min`
  return rest ? `${hours} h ${rest} min` : `${hours} h`
}

export const plural = (count: number, one: string, many = `${one}s`) => `${count} ${count === 1 ? one : many}`

/** A share as a percentage; a missing measurement is named, never shown as zero. */
export const percent = (share: number | null | undefined, digits = 1) =>
  share === null || share === undefined ? 'not measured' : `${(share * 100).toFixed(digits)}%`

/** A difference of two shares in percentage points, always with its sign. */
export const points = (share: number | null | undefined, digits = 1) => {
  if (share === null || share === undefined) return 'not measured'
  const value = (share * 100).toFixed(digits)
  return share > 0 ? `+${value}` : value.replace('-', '−')
}

/** snake_case code to plain words. */
export const words = (code: string) => {
  const text = code.replaceAll('_', ' ')
  return text.charAt(0).toUpperCase() + text.slice(1)
}

/** Names of the parts of a dataset, for the middle of a sentence. */
const SPLIT_NAMES: Record<string, string> = {
  test_id: 'familiar test',
  test_challenge: 'challenge test',
  test_authored: 'agent-written test',
}

export const splitName = (split: string) => SPLIT_NAMES[split] ?? split

export const SLOT_NAMES: Record<Slot, string> = {
  origin: 'From',
  destination: 'To',
  party_size: 'Travellers',
  earliest_departure: 'Leave after',
  arrival_deadline: 'Arrive by',
  max_extra_minor: 'Extra cost limit',
  nonstop: 'Direct flight',
  max_stops: 'Most stops',
}

export const SLOT_ORDER = Object.keys(SLOT_NAMES) as Slot[]

export const placeName = (airports: Airport[], id: string) =>
  airports.find((airport) => airport.id === id)?.name ?? id

export function slotText(
  slot: Slot,
  value: Omit<SlotValue, 'turn_index'> | null | undefined,
  airports: Airport[],
): string {
  if (!value) return 'Not given'
  switch (slot) {
    case 'origin':
    case 'destination':
      return placeName(airports, String(value.value))
    case 'max_extra_minor': {
      const basis = value.basis === 'person' ? ' each' : value.basis === 'party' ? ' in total' : ''
      return pounds(Number(value.value)) + basis
    }
    case 'nonstop':
      return value.modality === 'hard' ? 'Required' : 'Preferred'
    case 'earliest_departure':
    case 'arrival_deadline':
      return `${value.value}${value.comparison === 'exclusive' ? ', not at that minute' : ''}`
    default:
      return String(value.value)
  }
}

export const changed = ({ before, after }: SlotDiff) =>
  before?.value !== after?.value ||
  before?.comparison !== after?.comparison ||
  before?.basis !== after?.basis ||
  before?.modality !== after?.modality

/** Why an option is out, with the two numbers that decide it. */
export function rejectionText({ code, actual, limit, leg_id }: Rejection): string {
  const a = actual ?? 0
  const b = limit ?? 0
  switch (code) {
    case 'cancelled':
      return `${leg_id ?? 'A flight'} is cancelled`
    case 'departed':
      return `${leg_id ?? 'The flight'} has left`
    case 'transfer_too_short':
      return `${a} min to change, needs ${b}`
    case 'transfer_too_long':
      return `${duration(a)} to change, at most ${duration(b)}`
    case 'too_few_seats':
      return `${plural(a, 'seat')} left, needs ${b}`
    case 'departs_too_early':
      return `Leaves ${clock(a)}, limit ${clock(b)}`
    case 'arrives_too_late':
      return `Arrives ${clock(a)}, limit ${clock(b)}`
    case 'over_budget':
      return `${pounds(a)}, limit ${pounds(b)}`
    case 'too_many_stops':
      return `${plural(a, 'stop')}, at most ${b}`
  }
}

export const ACTION_NAMES = {
  clarify: 'Asked',
  propose: 'Offered',
  booked: 'Booked',
  infeasible: 'Nothing fits',
  answer: 'Answered',
  closed: 'Closed',
  handoff: 'Handed over',
  unresolved: 'Unresolved',
} as const
