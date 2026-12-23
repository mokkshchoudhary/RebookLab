'use client'

import { useEffect, useRef } from 'react'
import type { AgentTurn } from '@/lib/api-types'
import { ACTION_NAMES, words } from '@/lib/format'
import { Utterance } from '@/components/trip/Utterance'

const readAs = ({ intent, decision }: { intent: string; decision: string }) =>
  (decision === 'none' || decision === intent ? intent : `${intent}, ${decision}`).replaceAll('_', ' ')

export function MessageList({
  turns,
  calibrated,
  onEdit,
}: {
  turns: AgentTurn[]
  calibrated: boolean
  onEdit: (index: number) => void
}) {
  const end = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const container = end.current?.parentElement
    if (container) container.scrollTop = container.scrollHeight
  }, [turns.length])
  return (
    <div className="messages" aria-live="off">
      {turns.map((turn, index) => (
        <article className="message" key={`${turn.turn_index}-${turn.source}`}>
          {turn.source === 'text' && (
            <>
              <strong>Passenger</strong>
              <Utterance text={turn.utterance} changes={turn.prediction?.changeset.changes ?? []} />
              <button className="link" type="button" onClick={() => onEdit(index)}>
                Edit and compare
              </button>
            </>
          )}
          <strong>Agent</strong>
          <p role={index === turns.length - 1 ? 'status' : undefined}>{turn.reply}</p>
          <p className="soft detail">
            {ACTION_NAMES[turn.action]}.{' '}
            {turn.prediction
              ? `Read as: ${readAs(turn.prediction.changeset)}. Confidence ${Math.round(turn.prediction.confidence * 100)}%, ${calibrated ? 'calibrated' : 'not calibrated'}.`
              : 'Approved with the button.'}
          </p>
          {turn.interventions.map((item, itemIndex) => (
            <p className="soft detail" key={itemIndex}>
              Guard: {words(item.code)}
              {item.detail ? `, ${item.detail}` : ''}.
            </p>
          ))}
          {turn.failed_attempts.map((attempt) => (
            <p className="soft detail" key={attempt.operation_key}>
              Failed attempt: option {attempt.label}, {words(attempt.error)}.
            </p>
          ))}
        </article>
      ))}
      <div ref={end} />
    </div>
  )
}
