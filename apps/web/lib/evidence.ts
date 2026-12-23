import type { Evidence } from './api-types'

export type Piece = { text: string; names: string[] }

/** Cut a sentence where evidence spans begin and end. Overlapping spans give pieces with several names. */
export function pieces(text: string, spans: { evidence: Evidence; name: string }[]): Piece[] {
  // Offsets count code points, as Python does; a JavaScript string counts UTF-16 units.
  const letters = Array.from(text)
  const inside = spans.filter(({ evidence: { start, end } }) => start < end && end <= letters.length)
  const cuts = new Set([
    0,
    letters.length,
    ...inside.flatMap(({ evidence }) => [evidence.start, evidence.end]),
  ])
  const ordered = [...cuts].sort((a, b) => a - b)
  return ordered.slice(0, -1).map((from, index) => ({
    text: letters.slice(from, ordered[index + 1]).join(''),
    names: inside
      .filter(({ evidence }) => evidence.start <= from && evidence.end > from)
      .map(({ name }) => name),
  }))
}
