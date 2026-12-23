import type { Airport, OptionView } from '@/lib/api-types'
import { clock, placeName, pounds, rejectionText } from '@/lib/format'
import { Table, Tag } from '@/components/ui'

/** Every route the search returned, with the verdict of the planner and its numbers. */
export function OptionsTable({
  options,
  offered,
  airports,
}: {
  options: OptionView[]
  offered: string | null
  airports: Airport[]
}) {
  return (
    <Table label="Flight options">
      <caption>Flight options, prices for the whole party, times in UTC</caption>
      <thead>
        <tr>
          <th scope="col">Option</th>
          <th scope="col">Flights</th>
          <th scope="col">Leaves</th>
          <th scope="col">Arrives</th>
          <th scope="col">Change at</th>
          <th scope="col" className="n">
            Seats
          </th>
          <th scope="col" className="n">
            Extra
          </th>
          <th scope="col">Verdict</th>
        </tr>
      </thead>
      <tbody>
        {options.map(({ label, itinerary, feasible, rejections }) => {
          const { legs, total_extra_minor } = itinerary
          return (
            <tr key={label} className={label === offered ? 'offered' : undefined}>
              <th scope="row">{label}</th>
              <td>{legs.map((leg) => leg.id).join(', ')}</td>
              <td>{clock(legs[0].departs)}</td>
              <td>{clock(legs[legs.length - 1].arrives)}</td>
              <td>
                {legs.length === 1
                  ? 'Direct'
                  : `${placeName(airports, legs[0].destination)}, ${legs[1].departs - legs[0].arrives} min`}
              </td>
              <td className="n">{Math.min(...legs.map((leg) => leg.seats))}</td>
              <td className="n">{pounds(total_extra_minor)}</td>
              <td className="verdict">
                {feasible ? (
                  <Tag tone="good">{label === offered ? 'Offered' : 'Fits'}</Tag>
                ) : (
                  <Tag tone="bad">{rejections.map(rejectionText).join('; ')}</Tag>
                )}
              </td>
            </tr>
          )
        })}
      </tbody>
    </Table>
  )
}
