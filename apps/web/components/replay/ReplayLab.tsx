'use client'

import { useState } from 'react'
import { api } from '@/lib/api'
import { useLoad } from '@/lib/use-load'
import { useSession } from '@/lib/session'
import type { AgentTurn, ModelInfo, RunManifest, ScenarioInfo, ShockKind } from '@/lib/api-types'
import { Load, Tag } from '@/components/ui'
import { ACTION_NAMES, changed, clock, SLOT_NAMES, words } from '@/lib/format'
import { compareTurns } from '@/lib/divergence'

const DEMO = [
  "My flight was cancelled. We're two people going from Alder to Bracken. We have to arrive by 6 pm and stay together. I can spend £60 extra for both of us. I'd prefer a direct flight.",
  'Actually we need to be there by 5:30 pm. I can stretch to £80 total. Everything else stays the same.',
  'Yes, book that one.',
  'What time does it leave?',
  'Yes, D please.',
  'Yes, book E for both of us for £75.',
]

export function ReplayLab() {
  const [scenarios, retryScenarios] = useLoad('scenarios', api.scenarios)
  const [models, retryModels] = useLoad('models', api.models)
  const [runs, retryRuns] = useLoad('runs', api.runs)
  const retry = () => {
    retryScenarios()
    retryModels()
    retryRuns()
  }
  return (
    <>
      <Load from={scenarios} retry={retry}>
        {(scenarioList) => (
          <Load from={models} retry={retry}>
            {(modelList) => (
              <Load from={runs} retry={retry}>
                {(runList) => <Setup scenarioList={scenarioList} modelList={modelList} runList={runList} />}
              </Load>
            )}
          </Load>
        )}
      </Load>
    </>
  )
}

function Setup({
  scenarioList,
  modelList,
  runList,
}: {
  scenarioList: ScenarioInfo[]
  modelList: ModelInfo[]
  runList: RunManifest[]
}) {
  const [scenario, setScenario] = useState('last-two-seats')
  const [left, setLeft] = useState('rules')
  const [right, setRight] = useState(
    (modelList.find((model) => model.promoted) ?? modelList.find((model) => model.kind !== 'rules'))
      ?.model_id ?? 'rules',
  )
  const [script, setScript] = useState(DEMO.join('\n'))
  const [started, setStarted] = useState(false)
  const choose = (name: string) => {
    const opening = scenarioList.find((item) => item.name === name)?.opening_suggestion ?? ''
    setScenario(name)
    setScript((name === 'last-two-seats' ? DEMO : [opening, 'Yes, book that one.']).join('\n'))
    setStarted(false)
  }
  return (
    <div className="replayPage">
      <h1>Replay lab</h1>
      <section className="panel">
        <h2>Compare two models</h2>
        <div className="controls">
          <label>
            Scenario
            <select value={scenario} onChange={(event) => choose(event.target.value)}>
              {scenarioList.map((item) => (
                <option key={item.name} value={item.name}>
                  {item.title}
                </option>
              ))}
            </select>
          </label>
          <label>
            Left model
            <select value={left} onChange={(event) => setLeft(event.target.value)}>
              {modelList.map((item) => (
                <option value={item.model_id} key={item.model_id}>
                  {item.model_id}, {item.kind}
                </option>
              ))}
            </select>
          </label>
          <label>
            Right model
            <select value={right} onChange={(event) => setRight(event.target.value)}>
              {modelList.map((item) => (
                <option value={item.model_id} key={item.model_id}>
                  {item.model_id}, {item.kind}
                </option>
              ))}
            </select>
          </label>
        </div>
        <label className="messages">
          Messages, one per line
          <textarea rows={7} value={script} onChange={(event) => setScript(event.target.value)} />
        </label>
        <button className="main" disabled={!script.trim()} onClick={() => setStarted(true)}>
          Start
        </button>
      </section>
      {started && (
        <Pair
          key={`${scenario}:${left}:${right}:${script}`}
          scenario={scenario}
          leftModel={left}
          rightModel={right}
          messages={script
            .split('\n')
            .map((line) => line.trim())
            .filter(Boolean)}
        />
      )}
      <section className="panel">
        <h2>Stored runs</h2>
        <p>Stored cases carry the verdict of the independent checker. Live sandboxes do not.</p>
        {runList.length ? (
          <ul>
            {runList.slice(0, 8).map((run) => (
              <li key={run.run_id}>
                <a href={`/failures?run=${encodeURIComponent(run.run_id)}`}>{run.run_id} cases</a> ·{' '}
                <a href={api.reportUrl(run.run_id)}>HTML report</a>
              </li>
            ))}
          </ul>
        ) : (
          <p>
            No stored runs. Create one with{' '}
            <code>uv run rebooklab evaluate --profile smoke --split validation</code>.
          </p>
        )}
      </section>
    </div>
  )
}

function Pair({
  scenario,
  leftModel,
  rightModel,
  messages,
}: {
  scenario: string
  leftModel: string
  rightModel: string
  messages: string[]
}) {
  const left = useSession(scenario, leftModel, true)
  const right = useSession(scenario, rightModel, true)
  const [next, setNext] = useState(0)
  const [busy, setBusy] = useState(false)
  const [notice, setNotice] = useState('')
  const count = Math.max(left.view?.turns.length ?? 0, right.view?.turns.length ?? 0)
  async function advance(toEnd = false) {
    if (busy) return
    setBusy(true)
    try {
      for (let index = next; index < messages.length && (toEnd || index === next); index++) {
        await Promise.all([left.say(messages[index]), right.say(messages[index])])
        setNext(index + 1)
      }
    } catch (error) {
      setNotice(error instanceof Error ? error.message : 'A replay turn failed.')
    } finally {
      setBusy(false)
    }
  }
  async function fault(kind: ShockKind) {
    setBusy(true)
    try {
      await Promise.all([
        left.shock(
          kind,
          kind === 'lost_seats' || kind === 'price_change' ? offeredLeg(left.view) : undefined,
        ),
        right.shock(
          kind,
          kind === 'lost_seats' || kind === 'price_change' ? offeredLeg(right.view) : undefined,
        ),
      ])
      setNotice(`${words(kind)} scheduled in both sandboxes.`)
    } catch (error) {
      setNotice(error instanceof Error ? error.message : 'Fault scheduling failed.')
    } finally {
      setBusy(false)
    }
  }
  if (!left.view || !right.view) return <p role="status">Opening two sandboxes.</p>
  const rowStates = Array.from({ length: count }, (_, index) =>
    compareTurns(left.view?.turns[index], right.view?.turns[index]),
  )
  const firstDiff = rowStates.findIndex((item) => item.kind !== 'same')
  return (
    <section className="panel replayPair">
      <h2>Paired run</h2>
      {notice && <p role="status">{notice}</p>}
      <div className="controls">
        <button disabled={busy || next >= messages.length} onClick={() => void advance()}>
          Next message
        </button>
        <button disabled={busy || next >= messages.length} onClick={() => void advance(true)}>
          Play all
        </button>
        <button
          disabled={busy || left.view.finished || right.view.finished}
          onClick={() => void fault('lost_seats')}
        >
          Schedule lost seat
        </button>
        <button
          disabled={busy || left.view.finished || right.view.finished}
          onClick={() => void fault('price_change')}
        >
          Schedule changed fare
        </button>
        <button
          disabled={busy || left.view.finished || right.view.finished}
          onClick={() => void fault('response_lost')}
        >
          Schedule lost response
        </button>
        <button
          disabled={busy}
          onClick={() => {
            void Promise.all([left.reset(), right.reset()]).then(() => {
              setNext(0)
              setNotice('Both sandboxes reset.')
            })
          }}
        >
          Reset both sandboxes
        </button>
      </div>
      <p>
        {next} of {messages.length} messages sent.
      </p>
      <div className="replayTurns">
        {Array.from({ length: count }, (_, index) => (
          <ReplayRow
            key={index}
            index={index}
            left={left.view?.turns[index]}
            right={right.view?.turns[index]}
            leftName={leftModel}
            rightName={rightModel}
            firstDifference={index === firstDiff}
            branched={firstDiff >= 0 && index >= firstDiff}
          />
        ))}
      </div>
    </section>
  )
}

function offeredLeg(view: ReturnType<typeof useSession>['view']) {
  return view?.options.find((option) => option.label === view.quote_label)?.itinerary.legs[0]?.id
}

function ReplayRow({
  index,
  left,
  right,
  leftName,
  rightName,
  firstDifference,
  branched,
}: {
  index: number
  left?: AgentTurn
  right?: AgentTurn
  leftName: string
  rightName: string
  firstDifference: boolean
  branched: boolean
}) {
  const result = compareTurns(left, right)
  return (
    <article className="replayRow">
      <h3>
        Message {index + 1} {firstDifference && <Tag tone="changed">First difference</Tag>}
      </h3>
      {firstDifference && <p>{result.explanation}</p>}
      <div className="replayColumns">
        <TurnSide name={leftName} turn={left} branched={branched} />
        <TurnSide name={rightName} turn={right} branched={branched} />
      </div>
    </article>
  )
}

function TurnSide({ name, turn, branched }: { name: string; turn?: AgentTurn; branched: boolean }) {
  if (!turn)
    return (
      <section>
        <h3>{name}</h3>
        <p>Waiting for this side.</p>
      </section>
    )
  return (
    <section>
      <h3>
        {name} {branched && <Tag>Own branch</Tag>}
      </h3>
      <p>
        {ACTION_NAMES[turn.action]}
        {turn.quote_label && ` option ${turn.quote_label}`}.
      </p>
      <p>{turn.reply}</p>
      <p>
        State changes:{' '}
        {turn.diff
          .filter(changed)
          .map((item) => SLOT_NAMES[item.slot])
          .join(', ') || 'none'}
        .
      </p>
      <p className="soft">
        {turn.options
          .map(
            (item) =>
              `${item.label} ${clock(item.itinerary.legs.at(-1)?.arrives ?? 0)} ${item.feasible ? 'fits' : 'does not fit'}`,
          )
          .join('; ')}
      </p>
    </section>
  )
}
