import type {
  AgentTurn,
  CaseReplay,
  CaseResult,
  ModelInfo,
  ModelManifest,
  RunManifest,
  RunMetrics,
  ScenarioInfo,
  SessionView,
  ShockRequest,
} from './api-types'

/** An answer other than 2xx, or no answer at all (status 0). */
export class ApiFailure extends Error {
  constructor(
    message: string,
    readonly status: number,
    readonly code: string,
  ) {
    super(message)
  }

  get offline() {
    return this.status === 0
  }

  /** The session moved on without us, for example in another tab. */
  get conflict() {
    return this.status === 409
  }
}

async function request<T>(path: string, body?: unknown): Promise<T> {
  let response: Response
  try {
    response = await fetch(`/api${path}`, {
      method: body === undefined ? 'GET' : 'POST',
      headers: body === undefined ? undefined : { 'Content-Type': 'application/json' },
      body: body === undefined ? undefined : JSON.stringify(body),
      cache: 'no-store',
    })
  } catch {
    throw new ApiFailure('The local service does not answer.', 0, 'offline')
  }
  if (response.ok) return (await response.json()) as T
  const problem = await response.json().catch(() => null)
  // The proxy answers 500 without a body of ours when the service behind it is down.
  if (!problem?.code && response.status >= 500)
    throw new ApiFailure('The local service does not answer.', 0, 'offline')
  throw new ApiFailure(
    problem?.message ?? 'The service refused this request.',
    response.status,
    problem?.code ?? 'error',
  )
}

export const newKey = () => crypto.randomUUID().replaceAll('-', '')

export type CaseQuery = {
  model?: string
  policy?: string
  split?: string
  tag?: string
  stage?: string
  success?: boolean
  transcript?: boolean
  offset?: number
  limit?: number
}

export type ModelCard = ModelInfo & {
  manifest?: ModelManifest
  curves?: { epochs: Record<string, number>[] } | null
}

export type DatasetFacts = {
  profile: string
  seed: number
  fingerprint: string
  generator_version: string
  sizes: Record<string, number>
  turns: number
  groups: number
  overlap: Record<string, string[]> & { families: never }
}

export const api = {
  datasets: async () => (await request<{ datasets: DatasetFacts[] }>('/v1/datasets')).datasets,
  scenarios: () => request<ScenarioInfo[]>('/v1/scenarios'),
  models: () => request<ModelInfo[]>('/v1/models'),
  model: (id: string) => request<ModelCard>(`/v1/models/${encodeURIComponent(id)}`),

  createSession: (scenario: string, model: string) =>
    request<SessionView>('/v1/sessions', { scenario, model, seed: 0 }),
  session: (id: string) => request<SessionView>(`/v1/sessions/${id}`),
  reset: (id: string) => request<SessionView>(`/v1/sessions/${id}/reset`, {}),
  say: (id: string, utterance: string, key = newKey()) =>
    request<AgentTurn>(`/v1/sessions/${id}/turns`, { request_id: key, utterance }),
  confirm: (id: string, quoteId: string, revision: number, key: string) =>
    request<AgentTurn>(`/v1/sessions/${id}/confirm`, {
      quote_id: quoteId,
      session_revision: revision,
      idempotency_key: key,
    }),
  shock: (id: string, shock: Partial<ShockRequest> & Pick<ShockRequest, 'kind'>) =>
    request<SessionView>(`/v1/sessions/${id}/shocks`, { request_id: newKey(), ...shock }),

  runs: async () => (await request<{ runs: RunManifest[] }>('/v1/runs')).runs,
  run: (id: string) => request<{ manifest: RunManifest; metrics: RunMetrics }>(`/v1/runs/${id}`),
  cases: (id: string, query: CaseQuery = {}) => {
    const search = new URLSearchParams()
    for (const [name, value] of Object.entries(query))
      if (value !== undefined && value !== '') search.set(name, String(value))
    return request<{ cases: CaseResult[]; total: number; offset: number }>(`/v1/runs/${id}/cases?${search}`)
  },
  replay: (id: string, caseId: string, model: string, policy: string) =>
    request<CaseReplay>(
      `/v1/runs/${id}/cases/${encodeURIComponent(caseId)}?${new URLSearchParams({ model, policy })}`,
    ),
  reportUrl: (id: string) => `/api/v1/runs/${id}/report`,
}
