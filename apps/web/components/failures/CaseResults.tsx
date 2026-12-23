import type { CaseResult } from '@/lib/api-types'
import { ACTION_NAMES, splitName, words } from '@/lib/format'
import { codeWords } from '@/lib/cases'
import { Empty, Table } from '@/components/ui'
import styles from '@/app/failures/failures.module.css'

export function CaseResults({
  rows,
  total,
  offset,
  open,
  page,
}: {
  rows: CaseResult[]
  total: number
  offset: number
  open: (row: CaseResult) => void
  page: (offset: number) => void
}) {
  return (
    <>
      <p role="status">
        {total === 0 ? 'No case matches' : `Cases ${offset + 1} to ${offset + rows.length} of ${total}`}
      </p>
      {rows.length ? (
        <Table label="Failure cases">
          <thead>
            <tr>
              <th>Case</th>
              <th>Model</th>
              <th>Split</th>
              <th>Policy</th>
              <th>Should</th>
              <th>Did</th>
              <th>First failure</th>
              <th>What the checker found</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={`${row.case_id}-${row.model_id}-${row.policy}`}>
                <th scope="row">
                  <button className="link" onClick={() => open(row)}>
                    {row.case_id}
                  </button>
                </th>
                <td>{row.model_id}</td>
                <td>{words(splitName(row.split))}</td>
                <td>{words(row.policy)}</td>
                <td>{words(row.expected)}</td>
                <td>{ACTION_NAMES[row.final_action]}</td>
                <td>{words(row.first_failure)}</td>
                <td>
                  {row.failures.map(codeWords).join(', ') ||
                    (row.success ? 'nothing wrong' : 'no wrong booking')}
                </td>
              </tr>
            ))}
          </tbody>
        </Table>
      ) : (
        <Empty>Change a filter to see cases.</Empty>
      )}
      <div className={styles.actions}>
        <button disabled={offset === 0} onClick={() => page(Math.max(0, offset - 50))}>
          Previous 50
        </button>
        <button disabled={offset + 50 >= total} onClick={() => page(offset + 50)}>
          Next 50
        </button>
      </div>
    </>
  )
}
