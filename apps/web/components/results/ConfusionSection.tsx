'use client'

import { useState } from 'react'
import type { ConfusionMatrix } from '@/lib/api-types'
import { words } from '@/lib/format'
import { confusionRowShares } from '@/lib/results'
import { Table } from '@/components/ui'
import styles from '@/app/results/results.module.css'

export function ConfusionSection({ rows }: { rows: ConfusionMatrix[] }) {
  const models = [...new Set(rows.map((row) => row.model_id))]
  const heads = [...new Set(rows.map((row) => row.head))]
  const [model, setModel] = useState(models[0] ?? '')
  const [head, setHead] = useState(heads[0] ?? '')
  const matrix = rows.find((row) => row.model_id === model && row.head === head)
  const shares = matrix ? confusionRowShares(matrix.counts) : []
  return (
    <>
      <div className={styles.controls}>
        <label>
          Model
          <select value={model} onChange={(event) => setModel(event.target.value)}>
            {models.map((id) => (
              <option key={id}>{id}</option>
            ))}
          </select>
        </label>
        <label>
          Decision
          <select value={head} onChange={(event) => setHead(event.target.value)}>
            {heads.map((item) => (
              <option key={item} value={item}>
                {words(item)}
              </option>
            ))}
          </select>
        </label>
      </div>
      {matrix ? (
        <div className={styles.matrix}>
          <Table label={`Confusion matrix for ${model}, ${head}`}>
            <caption>
              Rows: what the passenger meant. Columns: what the model read. Shares are of the row.
            </caption>
            <thead>
              <tr>
                <th>Meant</th>
                {matrix.labels.map((label) => (
                  <th key={label}>{words(label)}</th>
                ))}
                <th>Total</th>
              </tr>
            </thead>
            <tbody>
              {matrix.labels.map((label, rowIndex) => {
                const total = matrix.counts[rowIndex].reduce((sum, value) => sum + value, 0)
                return (
                  <tr key={label}>
                    <th scope="row">{words(label)}</th>
                    {matrix.counts[rowIndex].map((count, colIndex) => (
                      <td
                        key={`${label}-${matrix.labels[colIndex]}`}
                        className={`${shares[rowIndex][colIndex] > 0 ? styles[`share${Math.min(4, Math.ceil(shares[rowIndex][colIndex] * 4))}`] : ''} ${rowIndex === colIndex ? styles.diagonal : ''}`}
                        aria-label={`${label} predicted ${matrix.labels[colIndex]}: ${count}, ${Math.round(shares[rowIndex][colIndex] * 100)} percent of row`}
                      >
                        {count}
                        {count > 0 && <small>{Math.round(shares[rowIndex][colIndex] * 100)}%</small>}
                      </td>
                    ))}
                    <td>{total}</td>
                  </tr>
                )
              })}
            </tbody>
          </Table>
        </div>
      ) : (
        <p className="soft">Not measured for this split.</p>
      )}
    </>
  )
}
