'use client'

import { useState } from 'react'
import Link from 'next/link'
import type { MetricValue } from '@/lib/api-types'
import { words } from '@/lib/format'
import { countText, intervalText, isCaseBasedMetric, metricText } from '@/lib/results'
import { Table } from '@/components/ui'

const STEP = 50

/** Every stored number of a split, with a way to the cases behind it. */
export function MetricsTable({ rows, runId }: { rows: MetricValue[]; runId: string }) {
  const [filter, setFilter] = useState('')
  const [shown, setShown] = useState(STEP)
  const terms = filter.toLowerCase().split(/\s+/).filter(Boolean)
  const matching = rows.filter((row) => {
    const text = `${words(row.metric)} ${row.model_id} ${row.policy} ${words(row.slice)}`.toLowerCase()
    return terms.every((term) => text.includes(term))
  })
  return (
    <>
      <label>
        Find a metric, model, policy or kind of case
        <input
          value={filter}
          onChange={(event) => {
            setFilter(event.target.value)
            setShown(STEP)
          }}
        />
      </label>
      <p role="status" className="soft">
        {matching.length} of {rows.length} numbers match.
      </p>
      {matching.length > 0 && (
        <Table label="All metrics">
          <thead>
            <tr>
              <th>Metric</th>
              <th>Model</th>
              <th>Policy</th>
              <th>Kind of case</th>
              <th>Value</th>
              <th>95% interval</th>
              <th>Groups</th>
              <th>Behind it</th>
            </tr>
          </thead>
          <tbody>
            {matching.slice(0, shown).map((row) => (
              <tr key={`${row.metric}-${row.model_id}-${row.policy}-${row.slice}`}>
                <td>{words(row.metric)}</td>
                <th scope="row">{row.model_id}</th>
                <td>{words(row.policy)}</td>
                <td>{words(row.slice.replace(':', ' '))}</td>
                <td>
                  {metricText(row)} <small className="soft">{countText(row)}</small>
                </td>
                <td>{intervalText(row)}</td>
                <td>{row.groups}</td>
                <td>{isCaseBasedMetric(row) && <Link href={casesHref(runId, row)}>Open cases</Link>}</td>
              </tr>
            ))}
          </tbody>
        </Table>
      )}
      {matching.length > shown && <button onClick={() => setShown(shown + STEP)}>Show {STEP} more</button>}
    </>
  )
}

function casesHref(runId: string, row: MetricValue) {
  const query = new URLSearchParams({ run: runId, model: row.model_id, split: row.split, policy: row.policy })
  if (row.slice !== 'all' && !row.slice.includes(':')) query.set('tag', row.slice)
  return `/failures?${query}`
}
