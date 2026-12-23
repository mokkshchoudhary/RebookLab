'use client'

import { useCallback, useEffect } from 'react'
import { useRouter, useSearchParams } from 'next/navigation'
import { api } from '@/lib/api'
import { Empty, Load } from '@/components/ui'
import { useLoad } from '@/lib/use-load'
import { RunResults } from './RunResults'

export function ResultsPage() {
  const params = useSearchParams()
  const router = useRouter()
  const [runs, retry] = useLoad(
    'runs',
    useCallback(() => api.runs(), []),
  )
  const ordered =
    runs.state === 'ready' ? [...runs.data].sort((a, b) => b.created_at.localeCompare(a.created_at)) : []
  const requested = params.get('run')
  const selected = ordered.find((item) => item.run_id === requested) ?? ordered[0]
  useEffect(() => {
    if (selected && !requested)
      router.replace(`/results?run=${encodeURIComponent(selected.run_id)}`, { scroll: false })
  }, [requested, router, selected])
  if (runs.state !== 'ready')
    return (
      <Load from={runs} retry={retry}>
        {() => null}
      </Load>
    )
  if (!selected)
    return (
      <Empty command="uv run rebooklab evaluate --profile smoke --split validation">
        No experiment runs are available.
      </Empty>
    )
  const chooseRun = (id: string) => {
    const next = new URLSearchParams(params.toString())
    next.set('run', id)
    router.replace(`/results?${next.toString()}`, { scroll: false })
  }
  return <RunResults key={selected.run_id} runId={selected.run_id} runs={ordered} onRun={chooseRun} />
}
