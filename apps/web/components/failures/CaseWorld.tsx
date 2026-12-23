import type { CaseReplay } from '@/lib/api-types'
import { changedSeats } from '@/lib/cases'
import { clock, placeName, plural, pounds, words } from '@/lib/format'
import { Table, Tag } from '@/components/ui'

type Row = [name: string, wanted: string, got?: string, wrong?: boolean]

/** The goal at the end of the conversation next to the booking that exists in the world. */
export function CaseWorld({ replay }: { replay: CaseReplay }) {
  const goal = replay.goal_stages.at(-1)
  const replacement = replay.final.replacements[0]
  const legs = (replacement?.leg_ids ?? []).flatMap(
    (id) => replay.final.legs.find((leg) => leg.id === id) ?? [],
  )
  const first = legs.at(0)
  const last = legs.at(-1)
  const seats = changedSeats(replay.initial, replay.final)
  const place = (id: string) => placeName(replay.final.airports, id)
  const rows: Row[] = []
  if (goal) {
    const { earliest_departure: from, latest_arrival: until, max_total_extra_minor: budget } = goal
    rows.push(
      [
        'Route',
        `${place(goal.origin)} to ${place(goal.destination)}`,
        first &&
          last &&
          `${place(first.origin)} to ${place(last.destination)}, ${legs.map((leg) => leg.id).join(', ')}`,
        first?.origin !== goal.origin || last?.destination !== goal.destination,
      ],
      [
        'Leaves',
        from === null ? 'Any time' : `${goal.departure_inclusive ? 'From' : 'After'} ${clock(from)}`,
        first && clock(first.departs),
        from !== null &&
          !!first &&
          (first.departs < from || (first.departs === from && !goal.departure_inclusive)),
      ],
      [
        'Arrives',
        until === null ? 'Any time' : `${goal.arrival_inclusive ? 'By' : 'Before'} ${clock(until)}`,
        last && clock(last.arrives),
        until !== null &&
          !!last &&
          (last.arrives > until || (last.arrives === until && !goal.arrival_inclusive)),
      ],
      [
        'Extra cost for all',
        budget === null ? 'No limit' : `At most ${pounds(budget)}`,
        replacement && pounds(replacement.total_extra_minor),
        budget !== null && !!replacement && replacement.total_extra_minor > budget,
      ],
      [
        'Travellers',
        String(goal.party_size),
        replacement && String(replacement.passengers.length),
        replacement?.passengers.length !== goal.party_size,
      ],
      [
        'Stops',
        goal.max_stops === null
          ? goal.prefer_nonstop
            ? 'Direct if possible'
            : 'Any'
          : goal.max_stops === 0
            ? 'Direct only'
            : `At most ${goal.max_stops}`,
        first && (legs.length === 1 ? 'Direct' : plural(legs.length - 1, 'stop')),
        goal.max_stops !== null && legs.length - 1 > goal.max_stops,
      ],
    )
  }
  return (
    <>
      <h3>What the passenger needed at the end{replacement ? ', and what was booked' : ''}</h3>
      {!replacement && <p>Nothing was booked.</p>}
      <Table label="Goal and booking">
        <thead>
          <tr>
            <th>Limit</th>
            <th>Needed</th>
            {replacement && <th>Booked</th>}
          </tr>
        </thead>
        <tbody>
          {rows.map(([name, wanted, got, wrong]) => (
            <tr key={name}>
              <th scope="row">{name}</th>
              <td>{wanted}</td>
              {replacement && <td>{wrong ? <Tag tone="bad">{got ?? 'unknown'}</Tag> : got}</td>}
            </tr>
          ))}
        </tbody>
      </Table>
      {seats.length > 0 && (
        <Table label="Seats that changed">
          <caption>Seats that changed during the conversation</caption>
          <thead>
            <tr>
              <th>Flight</th>
              <th>Before</th>
              <th>After</th>
              <th>Because of</th>
            </tr>
          </thead>
          <tbody>
            {seats.map((seat) => (
              <tr key={seat.id}>
                <th scope="row">{seat.id}</th>
                <td>{seat.before}</td>
                <td>{seat.after}</td>
                <td>
                  {replay.final.actions
                    .filter((action) => action.seat_delta[seat.id])
                    .map((action) =>
                      action.kind === 'commit_rebooking' ? 'This booking' : words(action.kind),
                    )
                    .join(', ')}
                </td>
              </tr>
            ))}
          </tbody>
        </Table>
      )}
    </>
  )
}
