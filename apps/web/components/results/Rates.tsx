'use client'

import { useState } from 'react'
import type { MetricValue, RunMetrics } from '@/lib/api-types'
import { points, words } from '@/lib/format'
import { countText, find, intervalGeometry, metricText } from '@/lib/results'
import { Table, Tag } from '@/components/ui'
import styles from '@/app/results/results.module.css'

const GOLD = 'gold-state'
const modelName = (id: string) => (id === GOLD ? 'Perfect understanding (diagnostic)' : id)

/** Every model on one 0 to 100% axis: a square for the value and a line for its 95% interval. */
export function RatePlot({ rows, metric }: { rows: MetricValue[]; metric: string }) {
  const shown = rows
    .filter((row) => row.metric === metric && row.policy === 'mandatory' && row.slice === 'all')
    .sort((a, b) => Number(a.model_id === GOLD) - Number(b.model_id === GOLD))
  if (!shown.length) return <p className="soft">Not measured for this split.</p>
  return (
    <div className={styles.rates}>
      {shown.map((row) => {
        const value = row.value ?? 0
        const low = row.ci_low ?? value
        const high = row.ci_high ?? value
        return (
          <div className={styles.rateRow} key={row.model_id}>
            <strong>{modelName(row.model_id)}</strong>
            <div className={styles.track} aria-hidden="true">
              <i style={{ left: `${low * 100}%`, width: `${(high - low) * 100}%` }} />
              <b style={{ left: `${value * 100}%` }} />
            </div>
            <span>
              {metricText(row)} <span className="soft">{countText(row)}</span>
            </span>
          </div>
        )
      })}
      <div className={`${styles.rateRow} ${styles.axis}`} aria-hidden="true">
        <span />
        <div>
          <span>0%</span>
          <span>50%</span>
          <span>100%</span>
        </div>
        <span />
      </div>
    </div>
  )
}

export function Differences({ rows }: { rows: RunMetrics['differences'] }) {
  const shown = rows.filter((row) => row.metric === 'valid_booking_rate' && row.slice === 'all')
  if (!shown.length) return <p className="soft">No pairs were compared on this split.</p>
  const reach = Math.max(
    0.05,
    ...shown.flatMap((row) => [Math.abs(row.ci_low ?? 0), Math.abs(row.ci_high ?? 0)]),
  )
  return (
    <Table label="Paired differences">
      <thead>
        <tr>
          <th>First minus second</th>
          <th>Points and 95% interval</th>
          <th>
            <div className={styles.diffAxis}>
              <span>second better</span>
              <span>first better</span>
            </div>
          </th>
          <th>First ahead</th>
          <th>Second ahead</th>
          <th>Both wrong</th>
          <th>Cases, groups</th>
        </tr>
      </thead>
      <tbody>
        {shown.map((row) => {
          const place = intervalGeometry(row.difference ?? 0, row.ci_low, row.ci_high, reach)
          return (
            <tr key={`${row.model_a}-${row.model_b}`}>
              <th scope="row">
                {row.model_a} minus {row.model_b}
              </th>
              <td>
                {points(row.difference)}{' '}
                <span className="soft">
                  ({points(row.ci_low)} to {points(row.ci_high)})
                </span>{' '}
                {row.small_sample && <Tag tone="changed">Small sample</Tag>}
              </td>
              <td>
                {place && (
                  <div className={`${styles.track} ${styles.diff}`} aria-hidden="true">
                    <i style={{ left: `${place.low}%`, width: `${place.high - place.low}%` }} />
                    <b style={{ left: `${place.value}%` }} />
                  </div>
                )}
              </td>
              <td>{row.only_a}</td>
              <td>{row.only_b}</td>
              <td>{row.both_wrong}</td>
              <td>
                {row.cases}, {row.groups}
              </td>
            </tr>
          )
        })}
      </tbody>
    </Table>
  )
}

const ASKING = [
  'valid_booking_rate',
  'false_confirmation_rate',
  'clarifications_per_task',
  'unnecessary_clarification_rate',
]

/** The same model with and without questions when its confidence is low. */
export function AskingPolicies({ rows }: { rows: MetricValue[] }) {
  const all = rows.filter((row) => row.slice === 'all')
  const models = [...new Set(all.filter((row) => row.policy === 'uncertainty').map((row) => row.model_id))]
  if (!models.length) return <p className="soft">This run did not test questions on low confidence.</p>
  return (
    <Table label="Asking when unsure">
      <thead>
        <tr>
          <th>Model</th>
          <th>Asks when</th>
          {ASKING.map((metric) => (
            <th key={metric}>{words(metric)}</th>
          ))}
        </tr>
      </thead>
      <tbody>
        {models.flatMap((model) =>
          (['mandatory', 'uncertainty'] as const).map((policy) => (
            <tr key={`${model}-${policy}`}>
              <th scope="row">{modelName(model)}</th>
              <td>{policy === 'mandatory' ? 'A needed fact is missing' : 'Also when confidence is low'}</td>
              {ASKING.map((metric) => (
                <Cell key={metric} row={find(all, { model, metric, policy })} />
              ))}
            </tr>
          )),
        )}
      </tbody>
    </Table>
  )
}

const SLICED = [
  'valid_booking_rate',
  'correct_abstention_rate',
  'false_confirmation_rate',
  'recovery_rate',
  'clarifications_per_task',
]

export function Slices({ rows }: { rows: MetricValue[] }) {
  const sliced = rows.filter((row) => row.policy === 'mandatory' && row.slice !== 'all')
  const names = [...new Set(sliced.map((row) => row.slice))].sort()
  const [chosen, setChosen] = useState('revision')
  const slice = names.includes(chosen) ? chosen : names[0]
  if (!slice) return <p className="soft">No kinds of case were stored for this split.</p>
  const shown = sliced.filter((row) => row.slice === slice)
  return (
    <>
      <label>
        Kind of case
        <select value={slice} onChange={(event) => setChosen(event.target.value)}>
          {names.map((name) => (
            <option key={name} value={name}>
              {words(name.replace(':', ' '))}
            </option>
          ))}
        </select>
      </label>
      <Table label="Results for this kind of case">
        <thead>
          <tr>
            <th>Model</th>
            {SLICED.map((metric) => (
              <th key={metric}>{words(metric)}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {[...new Set(shown.map((row) => row.model_id))].map((model) => (
            <tr key={model}>
              <th scope="row">{modelName(model)}</th>
              {SLICED.map((metric) => (
                <Cell key={metric} row={find(shown, { model, metric, slice })} />
              ))}
            </tr>
          ))}
        </tbody>
      </Table>
      {shown.some((row) => row.small_sample) && (
        <p className="soft">A small sample shows single cases, not a rate to rely on.</p>
      )}
    </>
  )
}

function Cell({ row }: { row: MetricValue | undefined }) {
  if (!row || !row.denominator) return <td className="soft">No cases</td>
  return (
    <td>
      {metricText(row)} <small className="soft">{countText(row)}</small>
    </td>
  )
}
