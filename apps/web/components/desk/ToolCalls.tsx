import type { ToolEvent } from '@/lib/api-types'
import { clock, words } from '@/lib/format'
import { Table } from '@/components/ui'

export function ToolCalls({ events }: { events: ToolEvent[] }) {
  return (
    <details>
      <summary>Tool calls</summary>
      {events.length ? (
        <Table label="Tool calls">
          <thead>
            <tr>
              <th>Number</th>
              <th>Tool</th>
              <th>Time</th>
              <th>Result or error</th>
            </tr>
          </thead>
          <tbody>
            {events.map((event) => (
              <tr key={event.seq}>
                <td>{event.seq}</td>
                <td>{words(event.tool)}</td>
                <td>{clock(event.at)} UTC</td>
                <td>{event.error ? words(event.error) : (event.result_id ?? 'Completed')}</td>
              </tr>
            ))}
          </tbody>
        </Table>
      ) : (
        <p>No tool calls yet.</p>
      )}
    </details>
  )
}
