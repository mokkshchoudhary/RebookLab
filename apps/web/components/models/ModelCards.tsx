'use client'

import { useState } from 'react'
import { api, type DatasetFacts, type ModelCard } from '@/lib/api'
import { duration, percent, splitName, words } from '@/lib/format'
import { useLoad } from '@/lib/use-load'
import { Empty, Load, Table, Tag } from '@/components/ui'
import styles from '@/app/models/models.module.css'

const KINDS: Record<string, string> = {
  rules: 'Patterns written by hand. Nothing is trained.',
  linear: 'Logistic classifiers on words and letter groups. One decision at a time.',
  neural: 'A two-way recurrent network with several outputs, trained from nothing on this data only.',
  pretrained: 'The public encoder all-MiniLM-L6-v2 (Apache-2.0) with its last layers tuned on this data.',
}

const VARIANTS: Record<string, string> = {
  main: 'Full training data',
  no_history: 'Trained and used without earlier messages',
  no_counterfactual: 'Trained without contrast pairs',
  size_matched: 'As many examples as without contrast pairs, but chosen at random',
}

const CHECKS: Record<string, string> = {
  groups_in_two_splits: 'A group of related cases in two splits',
  conversations_in_two_splits: 'The same conversation in two splits',
  challenge_families_seen_elsewhere: 'A challenge wording style used elsewhere',
  challenge_routes_seen_elsewhere: 'A challenge route used elsewhere',
}

export function ModelCards() {
  const [state, retry] = useLoad('models-and-data', async () => {
    const [models, datasets] = await Promise.all([api.models(), api.datasets()])
    return { cards: await Promise.all(models.map((model) => api.model(model.model_id))), datasets }
  })
  return (
    <Load from={state} retry={retry}>
      {({ cards, datasets }) => (
        <>
          <Models cards={cards} />
          <section>
            <h2>What is learned and what is computed</h2>
            <Table label="Learned and computed">
              <thead>
                <tr>
                  <th>Learned from data</th>
                  <th>Computed by fixed code</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>
                    Intent, what changed, which number is the budget or the deadline, firm or preferred, per
                    person or in total, consent
                  </td>
                  <td>
                    Finding times, amounts and places in the text, flights that fit, their order, prices, what
                    may be booked, every sentence of the agent
                  </td>
                </tr>
              </tbody>
            </Table>
          </section>
          <section>
            <h2>Data</h2>
            <Datasets datasets={datasets} />
          </section>
          <section>
            <h2>Limits</h2>
            <ul>
              <li>
                English only. Every sentence comes from a generator or a coding agent. No person wrote test
                cases.
              </li>
              <li>
                One day, no overnight trips, at most one change of flight, everybody in a party travels
                together.
              </li>
              <li>
                A time, amount or place that the finder does not recognise cannot be chosen by any model.
              </li>
              <li>
                Unusual word order and half sentences are the weak points. The Failures page shows real
                examples.
              </li>
              <li>The scores come from a simulated passenger. They say nothing about a real airline.</li>
            </ul>
          </section>
        </>
      )}
    </Load>
  )
}

function Models({ cards }: { cards: ModelCard[] }) {
  const [chosen, setChosen] = useState('')
  const trained = cards.filter((card) => card.manifest?.train_examples)
  const card =
    cards.find((item) => item.model_id === chosen) ?? cards.find((item) => item.promoted) ?? trained[0]
  if (!card) return <Empty command="uv run rebooklab train --profile smoke">No model is trained yet.</Empty>
  return (
    <section>
      <h2>Models</h2>
      <Table label="Models">
        <thead>
          <tr>
            <th>Model</th>
            <th>Kind</th>
            <th>Trained on</th>
            <th>Whole message right, validation</th>
            <th className="n">Parameters</th>
            <th className="n">Size</th>
            <th>Training</th>
            <th>Confidence</th>
          </tr>
        </thead>
        <tbody>
          {cards.map(({ manifest, ...item }) => (
            <tr key={item.model_id} className={item.model_id === card.model_id ? 'offered' : undefined}>
              <th scope="row">
                <button
                  className="link"
                  aria-pressed={item.model_id === card.model_id}
                  onClick={() => setChosen(item.model_id)}
                >
                  {item.model_id}
                </button>{' '}
                {item.promoted && <Tag tone="good">In use</Tag>}
              </th>
              <td>{words(item.kind)}</td>
              <td>
                {manifest?.train_examples
                  ? `${manifest.train_examples.toLocaleString('en')} messages`
                  : 'Nothing'}
              </td>
              <td>{manifest?.train_examples ? percent(manifest.best_validation) : 'See Results'}</td>
              <td className="n">{(item.parameters ?? 0).toLocaleString('en')}</td>
              <td className="n">{((item.size_bytes ?? 0) / 1e6).toFixed(1)} MB</td>
              <td>
                {manifest?.train_examples
                  ? `${duration(Math.max(1, Math.round(manifest.train_seconds / 60)))}, ${manifest.environment.device}`
                  : 'None'}
              </td>
              <td>{item.calibrated ? 'Calibrated' : 'Raw'}</td>
            </tr>
          ))}
        </tbody>
      </Table>
      <Details key={card.model_id} card={card} />
    </section>
  )
}

function Details({ card }: { card: ModelCard }) {
  const { manifest } = card
  const epochs = (card.curves?.epochs ?? []).filter((row) => Number.isFinite(row.train_loss))
  return (
    <article className="panel">
      <h3>{card.model_id}</h3>
      <p>
        {KINDS[card.kind]}{' '}
        {manifest?.train_examples ? `${VARIANTS[manifest.variant] ?? words(manifest.variant)}.` : ''}
      </p>
      {manifest && manifest.train_examples > 0 && (
        <dl className={styles.facts}>
          <dt>Seed</dt>
          <dd>{manifest.seed}</dd>
          <dt>Weights, SHA-256</dt>
          <dd>
            <code>{card.checksum}</code>
          </dd>
          <dt>Trained with</dt>
          <dd>
            Python {manifest.environment.python}
            {manifest.environment.torch && `, PyTorch ${manifest.environment.torch}`}
            {manifest.environment.sklearn && `, scikit-learn ${manifest.environment.sklearn}`}
            {manifest.environment.gpu && `, ${manifest.environment.gpu}`}
          </dd>
          <dt>Settings</dt>
          <dd>
            {Object.entries(manifest.architecture)
              .map(
                ([name, value]) =>
                  `${name.replaceAll('_', ' ')} ${typeof value === 'object' ? JSON.stringify(value) : value}`,
              )
              .join(', ')}
          </dd>
          {manifest.notes.length > 0 && (
            <>
              <dt>Notes</dt>
              <dd>{manifest.notes.join('. ').replaceAll('_', ' ').replaceAll('=', ' ')}.</dd>
            </>
          )}
        </dl>
      )}
      {epochs.length > 1 && (
        <>
          <div className={styles.charts}>
            <Curve
              title="Training loss"
              epochs={epochs}
              field="train_loss"
              show={(value) => value.toFixed(2)}
            />
            <Curve
              title="Whole message right on validation data"
              epochs={epochs}
              field="validation_metric"
              show={(value) => percent(value, 0)}
              top={1}
            />
          </div>
          <details>
            <summary>Values of every epoch</summary>
            <Table label="Training epochs">
              <thead>
                <tr>
                  <th>Epoch</th>
                  <th>Training loss</th>
                  <th>Whole message right</th>
                  <th>Seconds</th>
                </tr>
              </thead>
              <tbody>
                {epochs.map((row) => (
                  <tr key={row.epoch}>
                    <th scope="row">{row.epoch}</th>
                    <td>{row.train_loss.toFixed(3)}</td>
                    <td>{percent(row.validation_metric)}</td>
                    <td>{row.seconds?.toFixed(0) ?? 'not measured'}</td>
                  </tr>
                ))}
              </tbody>
            </Table>
          </details>
        </>
      )}
    </article>
  )
}

const WIDTH = 360
const HEIGHT = 130

/** One measure per chart, always from zero, with its highest and last value written out. */
function Curve({
  title,
  epochs,
  field,
  show,
  top,
}: {
  title: string
  epochs: Record<string, number>[]
  field: string
  show: (value: number) => string
  top?: number
}) {
  const high = top ?? Math.max(...epochs.map((row) => row[field]))
  const x = (index: number) => 40 + (index / (epochs.length - 1)) * (WIDTH - 90)
  const y = (value: number) => 10 + (1 - value / high) * (HEIGHT - 30)
  const last = epochs.length - 1
  return (
    <figure>
      <figcaption>{title}</figcaption>
      <svg
        viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
        role="img"
        aria-label={`${title} by epoch; values are listed below`}
      >
        {[0, high].map((value) => (
          <g key={value}>
            <line x1="40" x2={WIDTH - 50} y1={y(value)} y2={y(value)} />
            <text x="34" y={y(value) + 4} textAnchor="end">
              {show(value)}
            </text>
          </g>
        ))}
        <polyline points={epochs.map((row, index) => `${x(index)},${y(row[field])}`).join(' ')} />
        {epochs.map((row, index) => (
          <circle key={row.epoch} cx={x(index)} cy={y(row[field])} r="6">
            <title>{`Epoch ${row.epoch}: ${show(row[field])}`}</title>
          </circle>
        ))}
        <text x={x(last) + 6} y={y(epochs[last][field]) + 4}>
          {show(epochs[last][field])}
        </text>
        <text x={x(0)} y={HEIGHT - 4}>
          epoch {epochs[0].epoch}
        </text>
        <text x={x(last)} y={HEIGHT - 4} textAnchor="end">
          {epochs[last].epoch}
        </text>
      </svg>
    </figure>
  )
}

function Datasets({ datasets }: { datasets: DatasetFacts[] }) {
  if (!datasets.length)
    return <Empty command="uv run rebooklab data card --profile smoke">No dataset facts are published.</Empty>
  return datasets.map((data) => (
    <div className={styles.dataset} key={data.fingerprint}>
      <h3>
        {words(data.profile)}, seed {data.seed}
      </h3>
      <p>
        {Object.entries(data.sizes)
          .map(([split, size]) => `${size.toLocaleString('en')} ${splitName(split)}`)
          .join(', ')}{' '}
        conversations. {data.turns.toLocaleString('en')} messages in {data.groups.toLocaleString('en')}{' '}
        independent groups. Generator {data.generator_version}, fingerprint{' '}
        <code>{data.fingerprint.slice(0, 12)}</code>.
      </p>
      <Table label={`Overlap checks, ${data.profile}`}>
        <thead>
          <tr>
            <th>Must not happen</th>
            <th>Found</th>
          </tr>
        </thead>
        <tbody>
          {Object.entries(CHECKS).map(([key, name]) => (
            <tr key={key}>
              <th scope="row">{name}</th>
              <td>
                {data.overlap[key]?.length === 0 ? (
                  <Tag tone="good">None</Tag>
                ) : (
                  <Tag tone="bad">{data.overlap[key]?.join(', ') ?? 'not checked'}</Tag>
                )}
              </td>
            </tr>
          ))}
        </tbody>
      </Table>
    </div>
  ))
}
