import type { AgentTurn } from './api-types'
import { ACTION_NAMES, changed, SLOT_NAMES, SLOT_ORDER } from './format'

export type Divergence = { kind: 'same' | 'action' | 'offer' | 'constraint' | 'ended'; explanation: string }

function offer(turn: AgentTurn | undefined) {
  return turn?.quote_label ?? turn?.replacement?.leg_ids.join(',') ?? null
}

/** The limits whose meaning differs. When and in which order a model filled them does not matter. */
function differentSlots(left: AgentTurn, right: AgentTurn) {
  return SLOT_ORDER.filter((slot) =>
    changed({ slot, before: left.state.slots[slot] ?? null, after: right.state.slots[slot] ?? null }),
  )
}

export function compareTurns(left: AgentTurn | undefined, right: AgentTurn | undefined): Divergence {
  if (!left || !right)
    return { kind: 'ended', explanation: left ? 'The right side ended early.' : 'The left side ended early.' }
  if (left.action !== right.action)
    return {
      kind: 'action',
      explanation: `Left: ${ACTION_NAMES[left.action].toLowerCase()}. Right: ${ACTION_NAMES[right.action].toLowerCase()}.`,
    }
  if (offer(left) !== offer(right))
    return {
      kind: 'offer',
      explanation: `Left offers ${offer(left) ?? 'nothing'}, right offers ${offer(right) ?? 'nothing'}.`,
    }
  const slots = differentSlots(left, right)
  if (slots.length)
    return {
      kind: 'constraint',
      explanation: `Same answer, but these limits were read differently: ${slots.map((slot) => SLOT_NAMES[slot]).join(', ')}.`,
    }
  return { kind: 'same', explanation: 'The turns match.' }
}
