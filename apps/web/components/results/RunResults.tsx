'use client'

import { useState } from 'react'
import { useSearchParams } from 'next/navigation'
import type { RunManifest, RunMetrics } from '@/lib/api-types'
import { api } from '@/lib/api'
import { splitName, words } from '@/lib/format'
import { pickPrimaryComparison, primarySentence } from '@/lib/results'
import { Load, Notice } from '@/components/ui'
import { useLoad } from '@/lib/use-load'
import styles from '@/app/results/results.module.css'
import { AskingPolicies, Differences, RatePlot, Slices } from './Rates'
import { Confidence } from './Confidence'
import { ConfusionSection } from './ConfusionSection'
import { CostSection } from './CostSection'
import { MetricsTable } from './MetricsTable'
import { CompareRun } from './CompareRun'

export function RunResults({
  runId,
  runs,
  onRun,
}: {
  runId: string
  runs: RunManifest[]
  onRun: (id: string) => void
}) {
  const [loaded, retry] = useLoad(runId, () => api.run(runId))
  return (
    <>
      <div className={styles.controls}>
        <label>
          Run
          <select value={runId} onChange={(event) => onRun(event.target.value)}>
            {runs.map((run) => (
              <option key={run.run_id} value={run.run_id}>
                {run.title}, {run.run_id}
              </option>
            ))}
          </select>
        </label>
        <a href={api.reportUrl(runId)}>Open the HTML report</a>
      </div>
      <Load from={loaded} retry={retry}>
        {({ manifest, metrics }) => <Report manifest={manifest} metrics={metrics} runs={runs} />}
      </Load>
    </>
  )
}

function Report({
  manifest,
  metrics,
  runs,
}: {
  manifest: RunManifest
  metrics: RunMetrics
  runs: RunManifest[]
}) {
  const requested = useSearchParams().get('compare')
  // The evaluation plan answers its question on the challenge split.
  const [split, setSplit] = useState(
    manifest.splits.find((item) => item === 'test_challenge') ?? manifest.splits[0],
  )
  const rows = metrics.metrics.filter((row) => row.split === split)
  return (
    <div className={styles.page}>
      <header>
        <h1>{manifest.title}</h1>
        <p className="soft">
          Created {manifest.created_at.slice(0, 16).replace('T', ' ')} UTC. Data{' '}
          <code>{manifest.dataset_fingerprint.slice(0, 12)}</code>.
        </p>
      </header>
      {manifest.profile === 'smoke' && (
        <Notice>
          This is the small smoke profile. It shows that the pipeline works, not how good a model is.
        </Notice>
      )}
      {manifest.notes.map((note) => (
        <Notice key={note}>{note}</Notice>
      ))}
      {manifest.splits.length > 1 && (
        <div className={styles.splits} role="group" aria-label="Test set">
          {manifest.splits.map((item) => (
            <button key={item} aria-pressed={split === item} onClick={() => setSplit(item)}>
              {words(splitName(item))}
            </button>
          ))}
        </div>
      )}
      <section>
        <h2>Valid bookings</h2>
        <p>{primarySentence(pickPrimaryComparison(metrics.differences, split))}</p>
        <RatePlot rows={rows} metric="valid_booking_rate" />
        <h3>Right not to book</h3>
        <RatePlot rows={rows} metric="correct_abstention_rate" />
      </section>
      <section>
        <h2>Paired differences in valid bookings</h2>
        <Differences rows={metrics.differences.filter((row) => row.split === split)} />
        <p className="soft">
          &ldquo;Ahead&rdquo; counts cases. A model with several seeds scores the share of its seeds that got
          a case right, so one wrong seed is enough to be behind there.
        </p>
      </section>
      <section>
        <h2>By kind of case</h2>
        <Slices rows={rows} />
      </section>
      <section>
        <h2>Asking when unsure</h2>
        <AskingPolicies rows={rows} />
      </section>
      <section>
        <h2>Confidence</h2>
        <Confidence rows={metrics.reliability.filter((row) => row.split === split)} />
      </section>
      <section>
        <h2>What is mistaken for what</h2>
        <ConfusionSection rows={metrics.confusion.filter((row) => row.split === split)} />
      </section>
      <section>
        <h2>Cost</h2>
        <CostSection rows={metrics.costs} />
      </section>
      <section>
        <h2>All numbers for {splitName(split)}</h2>
        <MetricsTable rows={rows} runId={manifest.run_id} />
      </section>
      <section>
        <h2>Compare with another run</h2>
        <CompareRun runs={runs} current={manifest} metrics={metrics} requested={requested} />
      </section>
    </div>
  )
}
