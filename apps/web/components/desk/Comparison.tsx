'use client'

import { useState } from 'react'
import { api } from '@/lib/api'
import type { AgentTurn, SessionView } from '@/lib/api-types'
import { clock, pounds, slotText } from '@/lib/format'
import { SLOT_ORDER } from '@/lib/format'

export function Comparison({
  source,
  turns,
  index,
  onClose,
}: {
  source: SessionView
  turns: AgentTurn[]
  index: number
  onClose: () => void
}) {
  const [edited, setEdited] = useState(turns[index]?.utterance ?? '')
  const [result, setResult] = useState<{ original: SessionView; changed: SessionView } | null>(null)
  const [working, setWorking] = useState(false)
  const [error, setError] = useState('')
  async function run() {
    setWorking(true)
    setError('')
    try {
      const original = await replay(
        turns.slice(0, index + 1).map((turn) => turn.utterance),
        source,
      )
      const changed = await replay([...turns.slice(0, index).map((turn) => turn.utterance), edited], source)
      setResult({ original, changed })
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Comparison failed.')
    } finally {
      setWorking(false)
    }
  }
  return (
    <section className="panel">
      <h2>Change one word</h2>
      <label>
        Edited passenger message
        <textarea
          maxLength={500}
          rows={3}
          value={edited}
          onChange={(event) => setEdited(event.target.value)}
        />
      </label>
      <p>
        <button disabled={working || !edited.trim()} onClick={() => void run()}>
          Run the comparison
        </button>{' '}
        <button onClick={onClose}>Close</button>
      </p>
      {working && <p role="status">Running both sessions.</p>}
      {error && <p role="alert">{error}</p>}
      {result && (
        <div className="compareGrid">
          <CompareSide label="Original" view={result.original} other={result.changed} />
          <CompareSide label="Edited" view={result.changed} other={result.original} />
        </div>
      )}
    </section>
  )
}

async function replay(messages: string[], source: SessionView) {
  let view = await api.createSession(source.scenario, source.model.model_id)
  for (const message of messages) {
    await api.say(view.session_id, message)
    view = await api.session(view.session_id)
  }
  return view
}

function CompareSide({ label, view, other }: { label: string; view: SessionView; other: SessionView }) {
  const differences = SLOT_ORDER.filter(
    (slot) => JSON.stringify(view.state.slots[slot]) !== JSON.stringify(other.state.slots[slot]),
  )
  const verdictChanges = view.options.filter(
    (item) => other.options.find((candidate) => candidate.label === item.label)?.feasible !== item.feasible,
  )
  const offer = view.quote_label
    ? `Option ${view.quote_label}, ${pounds(view.quote?.total_extra_minor ?? 0)}`
    : 'No active offer'
  return (
    <section>
      <h3>{label}</h3>
      <p>{offer}</p>
      {differences.length ? (
        <ul>
          {differences.map((slot) => (
            <li key={slot}>{slotText(slot, view.state.slots[slot], view.airports)}</li>
          ))}
        </ul>
      ) : (
        <p>No constraint differences.</p>
      )}
      <p>Verdict changes: {verdictChanges.map((item) => item.label).join(', ') || 'none'}.</p>
      <p>
        Arrival options:{' '}
        {view.options
          .map((item) => `${item.label} ${clock(item.itinerary.legs.at(-1)?.arrives ?? 0)}`)
          .join(', ') || 'none'}
      </p>
    </section>
  )
}
