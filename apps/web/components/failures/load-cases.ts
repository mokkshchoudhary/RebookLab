import { api } from '@/lib/api'
import type { CaseResult } from '@/lib/api-types'

export async function loadCases(filters: {
  runId: string
  model: string
  policy: string
  split: string
  stage: string
  tag: string
  outcome: string
  stored: string
  search: string
  offset: number
}) {
  const runs = await api.runs()
  const run = runs.find((item) => item.run_id === filters.runId) ?? runs[0]
  if (!run) return { runs, manifest: null, cases: [], total: 0 }
  const manifest = (await api.run(run.run_id)).manifest
  const query = {
    model: filters.model || undefined,
    policy: filters.policy || undefined,
    split: filters.split || undefined,
    stage: filters.stage || undefined,
    tag: filters.tag || undefined,
    success: filters.outcome === 'all' ? undefined : false,
    transcript: filters.stored === 'any' ? undefined : true,
  }
  if (!filters.search) {
    const page = await api.cases(run.run_id, { ...query, offset: filters.offset, limit: 50 })
    return { runs, manifest, cases: page.cases, total: page.total }
  }
  const matches: CaseResult[] = []
  for (let pageOffset = 0, total = 1; pageOffset < total; pageOffset += 50) {
    const page = await api.cases(run.run_id, { ...query, offset: pageOffset, limit: 50 })
    total = page.total
    matches.push(...page.cases.filter((item) => item.case_id.includes(filters.search)))
  }
  return { runs, manifest, cases: matches.slice(filters.offset, filters.offset + 50), total: matches.length }
}
