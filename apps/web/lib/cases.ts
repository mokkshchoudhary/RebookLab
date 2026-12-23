import type {
  Basis,
  CaseReplay,
  ChangeSet,
  Comparison,
  Evidence,
  Modality,
  Slot,
  SlotChange,
  SlotOp,
  WorldSnapshot,
} from './api-types'
import { ACTION_NAMES, SLOT_NAMES, slotText } from './format'

export type ReadMeantRow = {
  label: string
  read: string
  meant: string
  differs: boolean
}

function changesetRows(read: ChangeSet | null, meant: ChangeSet | null): ReadMeantRow[] {
  const rows: ReadMeantRow[] = []
  if (!read && !meant) return rows
  const left = read?.changes ?? []
  const right = meant?.changes ?? []
  const slots = new Set([...left.map((item) => item.slot), ...right.map((item) => item.slot)])
  for (const slot of slots) {
    const actual = left.find((item) => item.slot === slot)
    const expected = right.find((item) => item.slot === slot)
    rows.push({
      label: SLOT_NAMES[slot],
      read: describeChange(actual),
      meant: describeChange(expected),
      differs: !same(actual, expected),
    })
  }
  if (read?.intent !== meant?.intent)
    rows.push({
      label: 'Intent',
      read: read?.intent ?? 'none',
      meant: meant?.intent ?? 'none',
      differs: true,
    })
  if (read?.decision !== meant?.decision)
    rows.push({
      label: 'Decision',
      read: read?.decision ?? 'none',
      meant: meant?.decision ?? 'none',
      differs: true,
    })
  return rows
}

function describeChange(change: SlotChange | undefined): string {
  if (!change) return 'not mentioned'
  if (change.operation === 'clear') return 'no longer matters'
  if (change.operation !== 'set') return 'unclear'
  return slotText(change.slot, { ...change, value: change.value ?? '' }, [])
}

function same(left: SlotChange | undefined, right: SlotChange | undefined): boolean {
  return (
    JSON.stringify(left && { ...left, evidence: undefined }) ===
    JSON.stringify(right && { ...right, evidence: undefined })
  )
}

export function readMeantRows(read: ChangeSet | null, meant: ChangeSet | null): ReadMeantRow[] {
  return changesetRows(read, meant)
}

export function changedSeats(before: WorldSnapshot, after: WorldSnapshot) {
  const prior = new Map(before.legs.map((leg) => [leg.id, leg.seats]))
  return after.legs.flatMap((leg) => {
    const seats = prior.get(leg.id)
    return seats === undefined || seats === leg.seats ? [] : [{ id: leg.id, before: seats, after: leg.seats }]
  })
}

const RIGHT_OUTCOME = {
  book: 'The right outcome was a booking within the limits.',
  abstain_impossible: 'No flight met the limits, so the right outcome was not to book.',
  abstain_withdrawn: 'The passenger withdrew, so the right outcome was not to book.',
  abstain_ambiguous: 'The passenger never clearly agreed, so the right outcome was not to book.',
  handoff: 'The passenger asked for a person, so the right outcome was a handoff.',
} as const

export function verdictSentence({ result }: CaseReplay): string {
  const did = result.booked
    ? 'The agent booked a flight'
    : `The agent did not book and ended with "${ACTION_NAMES[result.final_action].toLowerCase()}"`
  const found = result.failures.length ? `: ${result.failures.map(codeWords).join(', ')}` : ''
  return `${RIGHT_OUTCOME[result.expected]} ${did}. The checker calls that ${result.success ? 'right' : 'wrong'}${found}.`
}

export function codeWords(code: string): string {
  return code.replaceAll('_', ' ').replaceAll(':', ': ')
}

export type ReviewCase = {
  id: string
  provenance: 'coding-agent-authored' | 'human-imported' | 'forked-from-run'
  title: string
  turns: { utterance: string; gold: ChangeSet }[]
}

/** A stored case in the review format, to edit in private. It names its source and may not be used for scores. */
export function developmentCase(replay: CaseReplay) {
  const { result, initial } = replay
  const booking = initial.bookings[0]
  return {
    id: `dev-${replay.run_id}-${replay.case_id}-${result.model_id}`,
    source_family: 'forked-from-run',
    split: 'development',
    title: `Fork of ${replay.case_id}`,
    provenance: {
      run_id: replay.run_id,
      case_id: replay.case_id,
      group_id: result.group_id,
      split: result.split,
      model_id: result.model_id,
      scenario_fingerprint: replay.scenario_fingerprint,
      never_use_for: ['training', 'validation', 'test'],
    },
    booking: {
      origin: booking.origin,
      destination: booking.destination,
      party_size: booking.passengers.length,
    },
    airports: initial.airports,
    turns: replay.turns
      .filter(({ turn, gold }) => turn.source === 'text' && gold)
      .map(({ turn, gold }) => ({ utterance: turn.utterance, agent_text: turn.reply, gold })),
  }
}

/** Offers lines of JSON as a file. Nothing leaves the browser. */
export function saveLines(name: string, lines: unknown[]) {
  const link = document.createElement('a')
  link.href = URL.createObjectURL(
    new Blob([lines.map((line) => JSON.stringify(line)).join('\n')], { type: 'application/x-ndjson' }),
  )
  link.download = name
  link.click()
  URL.revokeObjectURL(link.href)
}

const intents = new Set([
  'request',
  'revise',
  'correct',
  'confirm',
  'reject',
  'question',
  'withdraw',
  'handoff',
  'ambiguous',
  'other',
])
const slots = new Set([
  'origin',
  'destination',
  'party_size',
  'earliest_departure',
  'arrival_deadline',
  'max_extra_minor',
  'nonstop',
  'max_stops',
])
const operations = new Set(['set', 'clear', 'ambiguous'])
const decisions = new Set(['none', 'approve', 'reject', 'conditional', 'ambiguous'])

export function parseReviewFile(text: string): { cases: ReviewCase[]; problems: string[] } {
  const cases: ReviewCase[] = []
  const problems: string[] = []
  if (!text.trim()) return { cases, problems: ['Line 1: enter one JSON case per line.'] }
  try {
    const whole: unknown = JSON.parse(text)
    const rows = Array.isArray(whole) ? whole : [whole]
    rows.forEach((raw, index) => {
      const problem = validateReviewCase(raw)
      if (problem) problems.push(`Line ${index + 1}: ${problem}`)
      else cases.push(toReviewCase(raw))
    })
    return { cases, problems }
  } catch {
    // JSONL is checked line by line below so one bad case does not hide later lines.
  }
  text.split(/\r?\n/).forEach((line, index) => {
    if (!line.trim()) return
    try {
      const raw: unknown = JSON.parse(line)
      const problem = validateReviewCase(raw)
      if (problem) problems.push(`Line ${index + 1}: ${problem}`)
      else cases.push(toReviewCase(raw))
    } catch {
      problems.push(`Line ${index + 1}: not valid JSON.`)
    }
  })
  return { cases, problems }
}

function validateReviewCase(raw: unknown): string | null {
  if (!isRecord(raw)) return 'case must be a JSON object.'
  if (typeof raw.id !== 'string' || !raw.id.trim()) return 'case needs an id.'
  if (!isRecord(raw.booking) || !Array.isArray(raw.airports))
    return 'case needs booking facts and an airport list.'
  const humanImport = raw.source_family === 'human-imported' || raw.consent === true
  if (raw.consent !== undefined && raw.consent !== true) return 'consent must be true.'
  if (humanImport && raw.consent !== true) return 'human imports need consent set to true.'
  if (humanImport && (typeof raw.annotator_alias !== 'string' || !raw.annotator_alias.trim()))
    return 'human imports need an annotator alias.'
  if (!Array.isArray(raw.turns) || raw.turns.length === 0) return 'case needs at least one turn.'
  const turnText = JSON.stringify(raw.turns)
  if (/[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}/i.test(turnText)) return 'email addresses are not accepted.'
  if (/(?:\+?\d[\d ()-]{7,}\d)/.test(turnText)) return 'phone numbers are not accepted.'
  for (const [index, turn] of raw.turns.entries()) {
    if (!isRecord(turn) || typeof turn.utterance !== 'string' || !isRecord(turn.gold))
      return `turn ${index + 1} needs utterance and gold.`
    const gold = turn.gold
    if (typeof gold.intent !== 'string' || !intents.has(gold.intent))
      return `turn ${index + 1} has an unknown intent.`
    if (gold.decision !== undefined && (typeof gold.decision !== 'string' || !decisions.has(gold.decision)))
      return `turn ${index + 1} has an unknown decision.`
    if (gold.changes !== undefined && !Array.isArray(gold.changes))
      return `turn ${index + 1} changes must be a list.`
    for (const change of (gold.changes ?? []) as unknown[]) {
      if (!isRecord(change) || typeof change.slot !== 'string' || !slots.has(change.slot))
        return `turn ${index + 1} has an unknown slot.`
      if (typeof change.operation !== 'string' || !operations.has(change.operation))
        return `turn ${index + 1} has an unknown operation.`
      if (typeof change.evidence === 'string') {
        const occurrence = typeof change.occurrence === 'number' ? change.occurrence : 0
        if (findOccurrence(turn.utterance, change.evidence, occurrence) < 0)
          return `turn ${index + 1} evidence is not in the requested occurrence.`
      }
    }
  }
  return null
}

function findOccurrence(text: string, phrase: string, wanted: number): number {
  if (!phrase || wanted < 0) return -1
  let start = 0
  for (let index = 0; index <= wanted; index += 1) {
    const found = text.indexOf(phrase, start)
    if (found < 0) return -1
    if (index === wanted) return found
    start = found + phrase.length
  }
  return -1
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function toReviewCase(raw: unknown): ReviewCase {
  const row = raw as Record<string, unknown>
  const source =
    row.source_family === 'human-imported' || row.consent === true
      ? 'human-imported'
      : row.source_family === 'forked-from-run'
        ? 'forked-from-run'
        : 'coding-agent-authored'
  return {
    id: String(row.id),
    provenance: source,
    title: typeof row.title === 'string' ? row.title : String(row.id),
    turns: (row.turns as Record<string, unknown>[]).map((turn) => {
      const utterance = String(turn.utterance)
      const rawGold = turn.gold as Record<string, unknown>
      const changes = Array.isArray(rawGold.changes)
        ? rawGold.changes.map((rawChange) => normalizeChange(rawChange, utterance))
        : []
      return {
        utterance,
        gold: {
          intent: rawGold.intent as ChangeSet['intent'],
          changes,
          decision: (rawGold.decision ?? 'none') as ChangeSet['decision'],
          option_ref: typeof rawGold.option_ref === 'string' ? rawGold.option_ref : null,
          unresolved: [],
        },
      }
    }),
  }
}

function normalizeChange(raw: unknown, utterance: string): SlotChange {
  if (!isRecord(raw)) throw new Error('Invalid change')
  const rawValue = raw.value
  const value =
    typeof rawValue === 'string' || typeof rawValue === 'number' || typeof rawValue === 'boolean'
      ? rawValue
      : null
  let evidence: Evidence | null = null
  if (typeof raw.evidence === 'string') {
    // Stored offsets count code points, as Python does.
    const from = findOccurrence(utterance, raw.evidence, Number(raw.occurrence ?? 0))
    const start = Array.from(utterance.slice(0, from)).length
    evidence = { start, end: start + Array.from(raw.evidence).length, text: raw.evidence }
  } else if (
    isRecord(raw.evidence) &&
    typeof raw.evidence.start === 'number' &&
    typeof raw.evidence.end === 'number' &&
    typeof raw.evidence.text === 'string'
  ) {
    evidence = { start: raw.evidence.start, end: raw.evidence.end, text: raw.evidence.text }
  }
  return {
    slot: raw.slot as Slot,
    operation: raw.operation as SlotOp,
    value,
    comparison: raw.comparison as Comparison | null | undefined,
    basis: raw.basis as Basis | null | undefined,
    modality: raw.modality as Modality | null | undefined,
    evidence,
  }
}
