'use client'

import { useState, type ReactNode } from 'react'
import type { Reliability } from '@/lib/api-types'
import { percent } from '@/lib/format'
import { nearestRiskCoveragePoint } from '@/lib/results'
import { Table } from '@/components/ui'
import styles from '@/app/results/results.module.css'

const SIDE = 240
const LEFT = 44
const TOP = 10

type Dot = { x: number; y: number; title: string }

/** Two measures of the stored confidence: is it honest, and does it find the wrong answers? */
export function Confidence({ rows }: { rows: Reliability[] }) {
  const models = [...new Set(rows.map((row) => row.model_id))]
  const [chosen, setChosen] = useState('')
  const [coverage, setCoverage] = useState(80)
  const model = models.includes(chosen) ? chosen : models.at(-1)
  const series = rows
    .filter((row) => row.model_id === model)
    .sort((a, b) => Number(a.calibrated) - Number(b.calibrated))
  const used = series.at(-1)
  if (!used) return <p className="soft">No confidence was measured on this split.</p>
  const point = nearestRiskCoveragePoint([used], coverage / 100)
  const risks = series.flatMap((row) => row.risk_coverage.map(([, , risk]) => risk))
  const riskTop = Math.ceil(Math.max(0.05, ...risks) * 20) / 20
  return (
    <>
      <label>
        Model
        <select value={model} onChange={(event) => setChosen(event.target.value)}>
          {models.map((id) => (
            <option key={id}>{id}</option>
          ))}
        </select>
      </label>
      {series.length > 1 && (
        <p className={styles.legend}>
          <span className={styles.one}>Raw confidence</span>
          <span className={styles.two}>Calibrated confidence</span>
        </p>
      )}
      <div className={styles.charts}>
        <figure>
          <figcaption>
            <h3>Confidence against accuracy</h3>
            On the dashed line the confidence is honest. Below it the model is too sure.
          </figcaption>
          <Plot
            xName="Mean confidence"
            yName="Correct"
            yTop={1}
            label="Accuracy by confidence. The values are in the table below."
          >
            <line className={styles.ideal} x1={LEFT} y1={TOP + SIDE} x2={LEFT + SIDE} y2={TOP} />
            {series.map((row, index) => (
              <Line key={String(row.calibrated)} second={index === 1} dots={binDots(row)} />
            ))}
          </Plot>
        </figure>
        <figure>
          <figcaption>
            <h3>Errors left when unsure turns are set aside</h3>
            Coverage is the share of turns that the model answers without a question.
          </figcaption>
          <Plot
            xName="Coverage"
            yName="Wrong"
            yTop={riskTop}
            label="Risk by coverage. The values are in the table below."
          >
            {series.map((row, index) => (
              <Line key={String(row.calibrated)} second={index === 1} small dots={riskDots(row, riskTop)} />
            ))}
            {point && (
              <line
                className={styles.pick}
                x1={LEFT + point.coverage * SIDE}
                x2={LEFT + point.coverage * SIDE}
                y1={TOP}
                y2={TOP + SIDE}
              />
            )}
          </Plot>
          <label>
            Wanted coverage, {coverage}%
            <input
              type="range"
              min="0"
              max="100"
              value={coverage}
              onChange={(event) => setCoverage(Number(event.target.value))}
            />
          </label>
          <p role="status">
            {point
              ? `Nearest measured point: answer when confidence is at least ${point.threshold.toFixed(2)}. That covers ${percent(point.coverage)} of turns, and ${percent(point.risk)} of those are wrong.`
              : 'Not measured.'}
          </p>
        </figure>
      </div>
      <Table label="Calibration scores">
        <thead>
          <tr>
            <th>Confidence</th>
            <th>Expected calibration error</th>
            <th>Brier score</th>
          </tr>
        </thead>
        <tbody>
          {series.map((row) => (
            <tr key={String(row.calibrated)}>
              <th scope="row">{kind(row)}</th>
              <td>{row.ece?.toFixed(3) ?? 'not measured'}</td>
              <td>{row.brier?.toFixed(3) ?? 'not measured'}</td>
            </tr>
          ))}
        </tbody>
      </Table>
      <details>
        <summary>Values behind both charts</summary>
        <div className={styles.charts}>
          <Table label="Accuracy by confidence">
            <thead>
              <tr>
                <th>Confidence</th>
                <th>Range</th>
                <th>Mean</th>
                <th>Correct</th>
                <th>Turns</th>
              </tr>
            </thead>
            <tbody>
              {series.flatMap((row) =>
                row.bins
                  .filter((bin) => bin.count)
                  .map((bin) => (
                    <tr key={`${row.calibrated}-${bin.low}`}>
                      <td>{kind(row)}</td>
                      <td>
                        {percent(bin.low, 0)} to {percent(bin.high, 0)}
                      </td>
                      <td>{percent(bin.mean_confidence)}</td>
                      <td>{percent(bin.accuracy)}</td>
                      <td>{bin.count}</td>
                    </tr>
                  )),
              )}
            </tbody>
          </Table>
          <Table label="Risk by coverage">
            <thead>
              <tr>
                <th>Confidence</th>
                <th>Threshold</th>
                <th>Coverage</th>
                <th>Wrong</th>
              </tr>
            </thead>
            <tbody>
              {series.flatMap((row) =>
                row.risk_coverage.map(([threshold, share, risk]) => (
                  <tr key={`${row.calibrated}-${threshold}`}>
                    <td>{kind(row)}</td>
                    <td>{threshold.toFixed(3)}</td>
                    <td>{percent(share)}</td>
                    <td>{percent(risk)}</td>
                  </tr>
                )),
              )}
            </tbody>
          </Table>
        </div>
      </details>
    </>
  )
}

const kind = (row: Reliability) => (row.calibrated ? 'Calibrated' : 'Raw')

const binDots = (row: Reliability): Dot[] =>
  row.bins.flatMap(({ mean_confidence: x, accuracy: y, count }) =>
    x === null || y === null
      ? []
      : [{ x, y, title: `${percent(y)} correct at ${percent(x)}, ${count} turns` }],
  )

const riskDots = (row: Reliability, top: number): Dot[] =>
  row.risk_coverage.map(([threshold, x, risk]) => ({
    x,
    y: risk / top,
    title: `${percent(risk)} wrong at ${percent(x)} coverage, threshold ${threshold.toFixed(2)}`,
  }))

function Plot({
  xName,
  yName,
  yTop,
  label,
  children,
}: {
  xName: string
  yName: string
  yTop: number
  label: string
  children: ReactNode
}) {
  return (
    <svg
      className={styles.chart}
      viewBox={`0 0 ${LEFT + SIDE + 24} ${TOP + SIDE + 40}`}
      role="img"
      aria-label={label}
    >
      {[0, 0.5, 1].map((share) => (
        <g key={share}>
          <line
            className={styles.grid}
            x1={LEFT}
            x2={LEFT + SIDE}
            y1={TOP + SIDE * share}
            y2={TOP + SIDE * share}
          />
          <text x={LEFT - 6} y={TOP + SIDE * share + 4} textAnchor="end">
            {percent(yTop * (1 - share), yTop < 0.2 ? 1 : 0)}
          </text>
          <text x={LEFT + SIDE * share} y={TOP + SIDE + 16} textAnchor="middle">
            {percent(share, 0)}
          </text>
        </g>
      ))}
      {children}
      <text x={LEFT + SIDE / 2} y={TOP + SIDE + 34} textAnchor="middle">
        {xName}
      </text>
      <text x={LEFT + 6} y={TOP + 14}>
        {yName}
      </text>
    </svg>
  )
}

function Line({ dots, second, small }: { dots: Dot[]; second: boolean; small?: boolean }) {
  const at = dots
    .map((dot) => ({ ...dot, x: LEFT + dot.x * SIDE, y: TOP + SIDE - dot.y * SIDE }))
    .sort((a, b) => a.x - b.x)
  return (
    <g className={second ? styles.second : styles.first}>
      <polyline points={at.map((dot) => `${dot.x},${dot.y}`).join(' ')} />
      {at.map((dot, index) => (
        <circle key={index} cx={dot.x} cy={dot.y} r={small ? 1.5 : 4}>
          <title>{dot.title}</title>
        </circle>
      ))}
    </g>
  )
}
