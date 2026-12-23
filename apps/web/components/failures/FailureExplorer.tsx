'use client'

import { useCallback, useState } from 'react'
import { useRouter, useSearchParams } from 'next/navigation'
import { api, ApiFailure } from '@/lib/api'
import type { CaseResult, RunManifest } from '@/lib/api-types'
import { useLoad } from '@/lib/use-load'
import { Empty, Load } from '@/components/ui'
import { CaseDetail } from './CaseDetail'
import { CaseFilters } from './CaseFilters'
import { CaseResults } from './CaseResults'
import { MissingTranscript } from './MissingTranscript'
import { loadCases } from './load-cases'

export function FailureExplorer() {
  const params = useSearchParams()
  const router = useRouter()
  const value = (key: string, fallback = '') => params.get(key) ?? fallback
  const runId = value('run')
  const model = value('model')
  const policy = value('policy')
  const split = value('split')
  const stage = value('stage')
  const tag = value('tag')
  const outcome = value('outcome', 'failed')
  const search = value('q')
  const stored = value('stored', 'stored')
  const offset = Number(value('offset', '0'))
  const caseId = params.get('case')
  const [copied, setCopied] = useState(false)
  const update = (key: string, nextValue: string) => {
    const next = new URLSearchParams(params.toString())
    if (nextValue) next.set(key, nextValue)
    else next.delete(key)
    if (key !== 'case') next.delete('case')
    if (key !== 'offset') next.delete('offset')
    if (key === 'run')
      for (const dependent of ['model', 'policy', 'split', 'stage', 'tag']) next.delete(dependent)
    router.replace(`/failures?${next}`)
  }
  const load = useCallback(
    () => loadCases({ runId, model, policy, split, stage, tag, outcome, stored, search, offset }),
    [runId, model, policy, split, stage, tag, outcome, stored, search, offset],
  )
  const [state, retry] = useLoad(
    `failures:${runId}:${model}:${policy}:${split}:${stage}:${tag}:${outcome}:${stored}:${search}:${offset}`,
    load,
  )
  const replayLoad = useCallback(() => {
    if (!caseId || !runId || !model || !policy)
      throw new Error('Choose a run, model and policy to open a case.')
    return api.replay(runId, caseId, model, policy)
  }, [caseId, runId, model, policy])
  const [replay, retryReplay] = useLoad(
    caseId ? `replay:${runId}:${caseId}:${model}:${policy}` : null,
    replayLoad,
  )
  const command = caseId
    ? `uv run rebooklab replay --run ${runId} --case ${caseId} --model ${model} --policy ${policy}`
    : ''
  if (caseId)
    return (
      <>
        <p>
          <button onClick={() => update('case', '')}>Back to the list</button>
        </p>
        {replay.state === 'failed' && replay.error instanceof ApiFailure && replay.error.status === 404 ? (
          <MissingTranscript caseId={caseId} command={command} />
        ) : (
          <Load from={replay} retry={retryReplay}>
            {(data) => (
              <CaseDetail
                replay={data}
                command={command}
                copied={copied}
                copy={async () => {
                  await navigator.clipboard.writeText(command)
                  setCopied(true)
                }}
              />
            )}
          </Load>
        )}
      </>
    )

  return (
    <Load from={state} retry={retry}>
      {(data) =>
        data.manifest ? (
          <>
            <CaseFilters
              manifest={data.manifest}
              runs={data.runs}
              values={{ model, policy, split, stage, tag, outcome, stored, search }}
              change={update}
            />
            <CaseResults
              rows={data.cases}
              total={data.total}
              offset={offset}
              page={(next) => update('offset', String(next))}
              open={(row) => openCase(row, data.manifest, params, router)}
            />
          </>
        ) : (
          <Empty command="uv run rebooklab evaluate --profile smoke --split validation">
            No run is stored yet.
          </Empty>
        )
      }
    </Load>
  )
}

function openCase(
  row: CaseResult,
  manifest: RunManifest,
  params: URLSearchParams,
  router: ReturnType<typeof useRouter>,
) {
  const next = new URLSearchParams(params.toString())
  next.set('case', row.case_id)
  next.set('run', manifest.run_id)
  next.set('model', row.model_id)
  next.set('policy', row.policy)
  router.push(`/failures?${next}`)
}
