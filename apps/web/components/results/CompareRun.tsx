'use client'

import { useState } from 'react'
import type { RunManifest, RunMetrics } from '@/lib/api-types'
import { api } from '@/lib/api'
import { splitName, words } from '@/lib/format'
import { countText, find, metricText } from '@/lib/results'
import { useLoad } from '@/lib/use-load'
import { Load, Notice, Table } from '@/components/ui'

const SHOWN = [
  ['valid_booking_rate', 'mandatory'],
  ['correct_abstention_rate', 'mandatory'],
  ['false_confirmation_rate', 'mandatory'],
  ['turn_exact', 'scripted'],
] as const

/** Two stored runs next to each other, for every model that both contain. */
export function CompareRun({
  runs,
  current,
  metrics,
  requested,
}: {
  runs: RunManifest[]
  current: RunManifest
  metrics: RunMetrics
  requested: string | null
}) {
  const others = runs.filter((run) => run.run_id !== current.run_id)
  const [chosen, setChosen] = useState(requested ?? '')
  const other = others.find((run) => run.run_id === chosen) ?? others[0]
  const [loaded, retry] = useLoad(other?.run_id ?? null, () => api.run(other.run_id))
  if (!other) return <p className="soft">There is no second run to compare with.</p>
  return (
    <>
      <label>
        Other run
        <select value={other.run_id} onChange={(event) => setChosen(event.target.value)}>
          {others.map((run) => (
            <option key={run.run_id} value={run.run_id}>
              {run.title}, {run.run_id}
            </option>
          ))}
        </select>
      </label>
      <Load from={loaded} retry={retry}>
        {(detail) => {
          const shared = current.models
            .map((model) => model.model_id)
            .filter((id) => detail.manifest.models.some((model) => model.model_id === id))
          const sides = [
            { manifest: current, values: metrics.metrics },
            { manifest: detail.manifest, values: detail.metrics.metrics },
          ]
          if (!shared.length) return <p>These runs have no model in common.</p>
          return (
            <>
              {detail.manifest.dataset_fingerprint !== current.dataset_fingerprint && (
                <Notice tone="changed">
                  These runs used different data. Their numbers are not a paired test.
                </Notice>
              )}
              <Table label="Run comparison">
                <thead>
                  <tr>
                    <th>Model</th>
                    <th>Run and split</th>
                    {SHOWN.map(([metric]) => (
                      <th key={metric}>{words(metric)}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {shared.flatMap((model) =>
                    sides.flatMap(({ manifest, values }) =>
                      manifest.splits.map((split) => (
                        <tr key={`${model}-${manifest.run_id}-${split}`}>
                          <th scope="row">{model}</th>
                          <td>
                            {manifest.run_id}, {splitName(split)}
                          </td>
                          {SHOWN.map(([metric, policy]) => {
                            const row = find(values, { model, metric, policy, split })
                            return (
                              <td key={metric}>
                                {row ? metricText(row) : 'not measured'}{' '}
                                <small className="soft">{row && countText(row)}</small>
                              </td>
                            )
                          })}
                        </tr>
                      )),
                    ),
                  )}
                </tbody>
              </Table>
            </>
          )
        }}
      </Load>
    </>
  )
}
