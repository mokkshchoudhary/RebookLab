'use client'

import type { CaseReplay } from '@/lib/api-types'
import { readMeantRows } from '@/lib/cases'
import { words } from '@/lib/format'
import { Table, Tag } from '@/components/ui'
import { Utterance } from '@/components/trip/Utterance'
import styles from '@/app/failures/failures.module.css'

export function CaseConversation({ replay }: { replay: CaseReplay }) {
  return (
    <>
      <h3>Conversation</h3>
      {replay.turns.map(({ turn, gold }, index) => {
        const wrong = replay.result.first_wrong_turn === index
        const rows = readMeantRows(turn.prediction?.changeset ?? null, gold)
        return (
          <article className={`${styles.turn} ${wrong ? styles.wrong : ''}`} key={turn.turn_index}>
            {wrong && <Tag tone="bad">First wrong message</Tag>}
            <h3>Passenger message {index + 1}</h3>
            <Utterance
              text={turn.utterance || 'Button confirmation'}
              changes={turn.prediction?.changeset.changes ?? []}
            />
            <p>
              <strong>Agent:</strong> {turn.reply}
            </p>
            {rows.length > 0 && (
              <Table label={`Read against meant for message ${index + 1}`}>
                <caption>Read against meant</caption>
                <thead>
                  <tr>
                    <th>Item</th>
                    <th>Read</th>
                    <th>Meant</th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map((row) => (
                    <tr key={row.label}>
                      <th scope="row">{row.label}</th>
                      <td>{row.differs ? <Tag tone="bad">{row.read}</Tag> : row.read}</td>
                      <td>{row.differs ? <Tag tone="changed">{row.meant}</Tag> : row.meant}</td>
                    </tr>
                  ))}
                </tbody>
              </Table>
            )}
            {turn.interventions.length > 0 && (
              <p>Guard action: {turn.interventions.map((item) => words(item.code)).join(', ')}.</p>
            )}
            {turn.failed_attempts.map((attempt) => (
              <p key={attempt.operation_key}>
                Booking attempt for option {attempt.label} failed: {words(attempt.error)}.
              </p>
            ))}
          </article>
        )
      })}
    </>
  )
}
