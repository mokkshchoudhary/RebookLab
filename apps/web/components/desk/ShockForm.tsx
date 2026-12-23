'use client'

import { useState } from 'react'
import type { SessionView, ShockKind } from '@/lib/api-types'
import { words } from '@/lib/format'

const KINDS: { value: ShockKind; label: string }[] = [
  { value: 'lost_seats', label: 'Lost seats' },
  { value: 'price_change', label: 'Changed fare' },
  { value: 'cancelled_leg', label: 'Cancelled flight' },
  { value: 'response_lost', label: 'Lost response' },
  { value: 'expired_quote', label: 'Expired offer' },
]

export function ShockForm({
  view,
  busy,
  onSchedule,
}: {
  view: SessionView
  busy: boolean
  onSchedule: (kind: ShockKind, leg?: string) => Promise<boolean>
}) {
  const [kind, setKind] = useState<ShockKind>('lost_seats')
  const [leg, setLeg] = useState(view.options[0]?.itinerary.legs[0]?.id ?? '')
  const [scheduled, setScheduled] = useState('')
  const legs = [
    ...new Map(view.options.flatMap((item) => item.itinerary.legs).map((item) => [item.id, item])).values(),
  ]
  const needsLeg = kind === 'lost_seats' || kind === 'price_change' || kind === 'cancelled_leg'
  async function schedule(event: React.FormEvent) {
    event.preventDefault()
    if (!(await onSchedule(kind, needsLeg ? leg : undefined))) return
    setScheduled(`${words(kind)} scheduled before the next booking${needsLeg && leg ? ` on ${leg}` : ''}.`)
  }
  return (
    <form className="panel" onSubmit={(event) => void schedule(event)}>
      <h2>Try a fault</h2>
      <div className="controls">
        <label>
          Fault
          <select value={kind} onChange={(event) => setKind(event.target.value as ShockKind)}>
            {KINDS.map((item) => (
              <option key={item.value} value={item.value}>
                {item.label}
              </option>
            ))}
          </select>
        </label>
        {needsLeg && (
          <label>
            Flight
            <select value={leg} onChange={(event) => setLeg(event.target.value)}>
              {legs.map((item) => (
                <option key={item.id}>{item.id}</option>
              ))}
            </select>
          </label>
        )}
        <button disabled={busy || (needsLeg && !leg)}>Schedule before the next booking</button>
      </div>
      {scheduled && <p role="status">{scheduled}</p>}
    </form>
  )
}
