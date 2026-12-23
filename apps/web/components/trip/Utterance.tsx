import type { SlotChange } from '@/lib/api-types'
import { pieces } from '@/lib/evidence'
import { SLOT_NAMES } from '@/lib/format'

/** The passenger's sentence with the words marked that each extracted value came from. */
export function Utterance({ text, changes }: { text: string; changes: SlotChange[] }) {
  const spans = changes.flatMap(({ slot, evidence }) =>
    evidence ? [{ evidence, name: SLOT_NAMES[slot] }] : [],
  )
  return (
    <p className="utterance">
      {pieces(text, spans).map((piece, index) =>
        piece.names.length ? (
          <mark key={index}>
            {piece.text}
            <small> {piece.names.join(', ')}</small>
          </mark>
        ) : (
          piece.text
        ),
      )}
    </p>
  )
}
