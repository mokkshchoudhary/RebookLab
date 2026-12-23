'use client'

import { useState } from 'react'
import { useSearchParams } from 'next/navigation'
import { api } from '@/lib/api'
import { useLoad } from '@/lib/use-load'
import { useSession } from '@/lib/session'
import type { ModelInfo, ScenarioInfo } from '@/lib/api-types'
import { Failure, Load, Notice } from '@/components/ui'
import { OptionsTable } from '@/components/trip/OptionsTable'
import { StateTable } from '@/components/trip/StateTable'
import { Timeline } from '@/components/trip/Timeline'
import { clock, plural } from '@/lib/format'
import { MessageList } from './MessageList'
import { Composer } from './Composer'
import { OfferPanel } from './OfferPanel'
import { ToolCalls } from './ToolCalls'
import { ShockForm } from './ShockForm'
import { Comparison } from './Comparison'

export function Desk() {
  const params = useSearchParams()
  const scenarioParam = params.get('scenario')
  const modelParam = params.get('model')
  const fromCase = params.get('case') && params.get('run')
  const [scenario, setScenario] = useState(scenarioParam ?? 'last-two-seats')
  const [model, setModel] = useState(modelParam ?? 'default')
  const [scenarios, retryScenarios] = useLoad('scenarios', api.scenarios)
  const [models, retryModels] = useLoad('models', api.models)
  const retry = () => {
    retryScenarios()
    retryModels()
  }
  return (
    <>
      {fromCase && (
        <Notice>
          Started from case {params.get('case')} of run {params.get('run')}. This is a new development case,
          not part of any test.
        </Notice>
      )}
      <Load from={scenarios} retry={retry}>
        {(scenarioList) => (
          <Load from={models} retry={retry}>
            {(modelList) => (
              <DeskReady
                key={`${scenario}:${model}`}
                scenario={scenario}
                model={model}
                scenarios={scenarioList}
                models={modelList}
                setScenario={setScenario}
                setModel={setModel}
                prefill={params.get('text') ?? ''}
                fresh={Boolean(fromCase)}
              />
            )}
          </Load>
        )}
      </Load>
    </>
  )
}

function DeskReady({
  scenario,
  model,
  scenarios,
  models,
  setScenario,
  setModel,
  prefill,
  fresh,
}: {
  scenario: string
  model: string
  scenarios: ScenarioInfo[]
  models: ModelInfo[]
  setScenario: (value: string) => void
  setModel: (value: string) => void
  prefill: string
  fresh: boolean
}) {
  const session = useSession(scenario, model, fresh)
  const view = session.view
  const [editIndex, setEditIndex] = useState<number | null>(null)
  const scenarioInfo = scenarios.find((item) => item.name === scenario) ?? scenarios[0]
  // The session keeps the failure and shows it; the caller only needs to know that there was one.
  const safely = (action: () => Promise<unknown>) =>
    action().then(
      () => true,
      () => false,
    )
  if (!view)
    return session.error ? (
      <Failure error={session.error} retry={() => void session.retry()} />
    ) : (
      <p role="status">Opening a sandbox.</p>
    )
  const last = view.turns.at(-1)
  const allEvents = view.turns.flatMap((turn) => turn.tool_events)
  const displayOptions =
    [...view.turns].reverse().find((turn) => turn.options.length)?.options ?? view.options
  const booked = view.turns.some((turn) => turn.replacement)
  return (
    <>
      {session.notice && <Notice>{session.notice}</Notice>}
      {session.error && <Failure error={session.error} retry={() => void session.retry()} />}
      <div className="deskSetup panel">
        <label>
          Scenario
          <select value={scenario} onChange={(event) => setScenario(event.target.value)}>
            {scenarios.map((item) => (
              <option key={item.name} value={item.name}>
                {item.title}
              </option>
            ))}
          </select>
        </label>
        <label>
          Model
          <select
            value={model === 'default' ? view.model.model_id : model}
            onChange={(event) => setModel(event.target.value)}
          >
            {models.map((item) => (
              <option key={item.model_id} value={item.model_id}>
                {item.model_id}, {item.kind}
                {item.promoted ? ', promoted' : ''}
              </option>
            ))}
          </select>
        </label>
        <button disabled={session.busy} onClick={() => void safely(session.reset)}>
          Reset this sandbox
        </button>
        <span>{clock(view.now)} UTC, simulated</span>
        <span>
          {view.booking.id}, {plural(view.booking.passengers.length, 'traveller')}, cancelled flight{' '}
          {view.original_leg?.id ?? 'not available'}.
        </span>
      </div>
      <div className="deskGrid">
        <section className="deskConversation panel">
          <h2>Conversation</h2>
          <MessageList turns={view.turns} calibrated={view.model.calibrated} onEdit={setEditIndex} />
          <Composer
            key={view.session_id}
            opening={scenarioInfo?.opening_suggestion ?? ''}
            initialText={prefill}
            disabled={session.busy}
            finished={view.finished}
            onSend={(text) => safely(() => session.say(text))}
            onStartOver={() => void safely(session.startOver)}
          />
          {editIndex !== null && (
            <Comparison
              key={`${editIndex}-${view.session_id}`}
              source={view}
              turns={view.turns}
              index={editIndex}
              onClose={() => setEditIndex(null)}
            />
          )}
        </section>
        <aside className="deskFacts">
          <OfferPanel
            view={view}
            options={displayOptions}
            busy={session.busy || view.finished}
            onConfirm={() => {
              const quote = view.quote
              if (quote) void safely(() => session.confirm(quote.id, view.state.revision))
            }}
          />
          <section className="panel">
            <h2>Flight options</h2>
            {booked && <p className="soft">Availability at the last search, before the booking.</p>}
            <OptionsTable options={displayOptions} offered={view.quote_label} airports={view.airports} />
          </section>
          <section className="panel">
            <h2>Route timeline</h2>
            <Timeline options={displayOptions} offered={view.quote_label} state={view.state} />
          </section>
          <section className="panel">
            <h2>Trip state</h2>
            <StateTable state={view.state} diff={last?.diff ?? []} airports={view.airports} />
          </section>
          <ToolCalls events={allEvents} />
          <ShockForm
            key={view.session_id}
            view={{ ...view, options: displayOptions }}
            busy={session.busy || view.finished}
            onSchedule={(kind, leg) => safely(() => session.shock(kind, leg))}
          />
        </aside>
      </div>
    </>
  )
}
