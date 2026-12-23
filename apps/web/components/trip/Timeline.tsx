import type { DialogueState, OptionView } from '@/lib/api-types'
import { clock, minuteOf } from '@/lib/format'
import { timeScale } from '@/lib/timeline'

/** All options on one clock. The options table next to it carries the same facts as text. */
export function Timeline({
  options,
  offered,
  state,
}: {
  options: OptionView[]
  offered: string | null
  state: DialogueState
}) {
  const limit = (slot: 'earliest_departure' | 'arrival_deadline') => {
    const value = state.slots[slot]?.value
    return value === undefined ? null : minuteOf(String(value))
  }
  const deadline = limit('arrival_deadline')
  const earliest = limit('earliest_departure')
  const scale = timeScale(options, [deadline, earliest])
  if (!scale) return null
  const { x, ticks } = scale
  return (
    <figure className="timeline" aria-label="Options on a clock; the table lists the same times">
      <div className="track hours" aria-hidden="true">
        {ticks.map((minute) => (
          <span key={minute} style={{ left: `${x(minute)}%` }}>
            {clock(minute)}
          </span>
        ))}
      </div>
      {options.map(({ label, itinerary: { legs }, feasible }) => (
        <div key={label} className="row" aria-hidden="true">
          <b>{label}</b>
          <div className={`track ${feasible ? '' : 'out'} ${label === offered ? 'offered' : ''}`}>
            {ticks.map((minute) => (
              <i key={minute} className="tick" style={{ left: `${x(minute)}%` }} />
            ))}
            {legs.length > 1 && (
              <i
                className="wait"
                style={{
                  left: `${x(legs[0].arrives)}%`,
                  width: `${x(legs[1].departs) - x(legs[0].arrives)}%`,
                }}
              />
            )}
            {legs.map((leg) => (
              <span
                key={leg.id}
                className="leg"
                style={{ left: `${x(leg.departs)}%`, width: `${x(leg.arrives) - x(leg.departs)}%` }}
              >
                {leg.id}
              </span>
            ))}
            {deadline !== null && <i className="limit" style={{ left: `${x(deadline)}%` }} />}
            {earliest !== null && <i className="limit" style={{ left: `${x(earliest)}%` }} />}
          </div>
        </div>
      ))}
      <figcaption className="soft">
        {deadline !== null && `Line at ${clock(deadline)}: arrive by. `}
        {earliest !== null && `Line at ${clock(earliest)}: leave after. `}
        Hatched: waiting between flights. Faded: does not fit.
      </figcaption>
    </figure>
  )
}
