'use client'

import { useState } from 'react'
import example from '@/app/review/example.json'
import { parseReviewFile, saveLines, type ReviewCase } from '@/lib/cases'
import { plural } from '@/lib/format'
import { pieces } from '@/lib/evidence'
import { Empty, Notice, Table } from '@/components/ui'
import styles from '@/app/review/review.module.css'

type Verdict = 'agree' | 'disagree' | 'unsure'
type Review = { verdict: Verdict; note: string }

const SOURCES: Record<ReviewCase['provenance'], string> = {
  'coding-agent-authored': 'written by a coding agent',
  'human-imported': 'written by a person',
  'forked-from-run': 'taken from a stored run',
}

export function ReviewWorkspace() {
  const [text, setText] = useState('')
  const [cases, setCases] = useState<ReviewCase[]>([])
  const [problems, setProblems] = useState<string[]>([])
  const [reviews, setReviews] = useState<Record<string, Review>>({})
  const [notice, setNotice] = useState('')

  function loadText(value: string) {
    setText(value)
    const result = parseReviewFile(value)
    setCases(result.cases)
    setProblems(result.problems)
    setReviews({})
    setNotice(
      `${plural(result.cases.length, 'case')} loaded. ${plural(result.problems.length, 'problem')} found.`,
    )
  }

  async function readFile(file: File | undefined) {
    if (!file) return
    loadText(await file.text())
  }

  function saveReview(id: string, update: Partial<Review>) {
    setReviews((current) => ({
      ...current,
      [id]: { verdict: current[id]?.verdict ?? 'unsure', note: current[id]?.note ?? '', ...update },
    }))
  }

  function download() {
    const lines = cases.map((item) => ({
      case_id: item.id,
      verdict: reviews[item.id]?.verdict ?? 'unsure',
      note: reviews[item.id]?.note ?? '',
    }))
    saveLines('rebooklab-review.jsonl', lines)
    setNotice('Review downloaded.')
  }

  return (
    <>
      <div className={styles.source}>
        <label>
          Choose a JSONL file
          <input
            type="file"
            accept=".jsonl,.json,application/json"
            onChange={(event) => void readFile(event.target.files?.[0])}
          />
        </label>
        <label>
          Or paste JSONL here
          <textarea value={text} onChange={(event) => setText(event.target.value)} />
        </label>
      </div>
      <div className={styles.actions}>
        <button onClick={() => loadText(text)}>Check pasted cases</button>
        <button onClick={() => loadText(example.map((item) => JSON.stringify(item)).join('\n'))}>
          Load the example
        </button>
        <button onClick={download} disabled={!cases.length}>
          Download the review
        </button>
        <span role="status">{notice}</span>
      </div>
      {problems.length > 0 && (
        <Notice tone="bad">
          <p>Problems</p>
          <ul>
            {problems.map((problem) => (
              <li key={problem}>{problem}</li>
            ))}
          </ul>
        </Notice>
      )}
      {cases.length === 0 ? (
        <Empty>No cases are loaded. The example shows the format.</Empty>
      ) : (
        <p>
          {cases.filter((item) => reviews[item.id]).length} of {cases.length} cases reviewed.
        </p>
      )}
      {cases.map((item) => (
        <CaseCard key={item.id} item={item} review={reviews[item.id]} save={saveReview} />
      ))}
    </>
  )
}

function CaseCard({
  item,
  review,
  save,
}: {
  item: ReviewCase
  review?: Review
  save: (id: string, update: Partial<Review>) => void
}) {
  return (
    <article className={styles.case}>
      <h2>{item.title}</h2>
      <p>
        Case {item.id}. The wording was {SOURCES[item.provenance]}.
      </p>
      {item.turns.map((turn, index) => (
        <section className={styles.turn} key={`${item.id}-${index}`}>
          <h3>Message {index + 1}</h3>
          <blockquote>{turn.utterance}</blockquote>
          <Table label={`Labels for message ${index + 1}`}>
            <thead>
              <tr>
                <th>Intent</th>
                <th>Decision</th>
                <th>Changes</th>
                <th>Evidence</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>{turn.gold.intent}</td>
                <td>{turn.gold.decision ?? 'none'}</td>
                <td>
                  {turn.gold.changes
                    .map(
                      (change) =>
                        `${change.slot.replaceAll('_', ' ')}: ${change.operation} ${change.value ?? ''}`,
                    )
                    .join('; ') || 'No slot changes'}
                </td>
                <td>
                  {turn.gold.changes.some((change) => change.evidence?.text) ? (
                    <EvidenceText
                      text={turn.utterance}
                      phrases={turn.gold.changes
                        .map((change) => change.evidence?.text)
                        .filter((phrase): phrase is string => Boolean(phrase))}
                    />
                  ) : (
                    'None marked'
                  )}
                </td>
              </tr>
            </tbody>
          </Table>
        </section>
      ))}
      <fieldset className={styles.choice}>
        <legend>Do you agree with these labels?</legend>
        {(['agree', 'disagree', 'unsure'] as const).map((value) => (
          <label key={value}>
            <input
              type="radio"
              name={`verdict-${item.id}`}
              checked={(review?.verdict ?? 'unsure') === value}
              onChange={() => save(item.id, { verdict: value })}
            />
            {value}
          </label>
        ))}
      </fieldset>
      <label className={styles.note}>
        Optional note
        <textarea
          value={review?.note ?? ''}
          onChange={(event) => save(item.id, { note: event.target.value })}
        />
      </label>
    </article>
  )
}

function EvidenceText({ text, phrases }: { text: string; phrases: string[] }) {
  const spans = phrases.flatMap((phrase) => {
    const start = text.indexOf(phrase)
    return start < 0
      ? []
      : [{ evidence: { start, end: start + phrase.length, text: phrase }, name: 'evidence' }]
  })
  return (
    <>
      {pieces(text, spans).map((piece, index) =>
        piece.names.length ? <mark key={index}>{piece.text}</mark> : <span key={index}>{piece.text}</span>,
      )}
    </>
  )
}
