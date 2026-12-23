import type { CostRow } from '@/lib/api-types'
import { Table } from '@/components/ui'
import styles from '@/app/results/results.module.css'

const bytes = (value: number | null) =>
  value === null ? 'not measured' : `${(value / 1048576).toFixed(1)} MB`
const time = (value: number | null) => (value === null ? 'not measured' : `${value.toFixed(1)} ms`)

export function CostSection({ rows }: { rows: CostRow[] }) {
  if (!rows.length) return <p className="soft">Cost measurements were not stored.</p>
  return (
    <Table label="Model cost measurements">
      <thead>
        <tr>
          <th>Model</th>
          <th>Size</th>
          <th>Parameters</th>
          <th>Training</th>
          <th>Peak memory</th>
          <th>Cold start</th>
          <th>Predictor p50 / p95</th>
          <th>End to end p50 / p95</th>
          <th>Turns per second</th>
          <th>Device</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((row) => (
          <tr key={row.model_id}>
            <th>{row.model_id}</th>
            <td>{bytes(row.size_bytes)}</td>
            <td>{row.parameters.toLocaleString()}</td>
            <td>{row.train_seconds.toFixed(1)} s</td>
            <td>{bytes(row.peak_memory_bytes)}</td>
            <td>{time(row.cold_start_ms)}</td>
            <td>
              {time(row.p50_ms)} / {time(row.p95_ms)}
            </td>
            <td>
              {time(row.end_to_end_p50_ms)} / {time(row.end_to_end_p95_ms)}
            </td>
            <td>{row.turns_per_second.toFixed(1)}</td>
            <td className={styles.wrap}>{row.device}</td>
          </tr>
        ))}
      </tbody>
    </Table>
  )
}
