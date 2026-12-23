import type { SessionView } from '@/lib/api-types'
import { clock, minuteOf, placeName, pounds, plural, words } from '@/lib/format'

export function OfferPanel({
  view,
  options,
  busy,
  onConfirm,
}: {
  view: SessionView
  options: SessionView['options']
  busy: boolean
  onConfirm: () => void
}) {
  const quote = view.quote
  const option = options.find((item) => item.label === view.quote_label)
  const replacement = view.turns.at(-1)?.replacement
  if (replacement) {
    const legs = replacement.leg_ids
      .map((id) => options.flatMap((item) => item.itinerary.legs).find((leg) => leg.id === id))
      .filter((leg) => leg !== undefined)
    const deadline = view.state.slots.arrival_deadline?.value
    const arrives = legs.at(-1)?.arrives
    const spare = typeof deadline === 'string' && arrives !== undefined ? minuteOf(deadline) - arrives : null
    const unused = view.turns.at(-1)?.unused_budget_minor
    const failed = view.turns.flatMap((turn) => turn.failed_attempts)
    return (
      <section className="panel">
        <h2>Booking {replacement.id}</h2>
        <p>
          {plural(replacement.passengers.length, 'traveller')}, {pounds(replacement.total_extra_minor)} extra,
          arrival {arrives === undefined ? 'unknown' : clock(arrives)}
          {spare === null ? '' : `, ${spare} minutes to spare`}.
        </p>
        <p>
          Unused budget: {unused === null || unused === undefined ? 'no limit was given' : pounds(unused)}.
        </p>
        <ul>
          {replacement.passengers.map((name) => (
            <li key={name}>
              {name}: {replacement.leg_ids.join(', ')}
            </li>
          ))}
        </ul>
        {failed.length > 0 && (
          <>
            <h3>Failed attempts before it</h3>
            <ul>
              {failed.map((attempt) => (
                <li key={attempt.operation_key}>
                  Option {attempt.label}: {words(attempt.error).toLowerCase()}. Nothing was booked.
                </li>
              ))}
            </ul>
          </>
        )}
      </section>
    )
  }
  if (!quote || !option)
    return (
      <section className="panel">
        <h2>Offer</h2>
        <p>
          {view.turns.length === 0
            ? 'Nothing has been offered yet.'
            : view.turns.at(-1)?.action === 'closed'
              ? 'The offer was withdrawn.'
              : view.turns.at(-1)?.action === 'infeasible'
                ? 'Nothing fits the binding limits.'
                : 'No active offer. Send an updated request to search again.'}
        </p>
      </section>
    )
  const [first, second] = option.itinerary.legs
  const route = second
    ? `${first.id} ${clock(first.departs)} to ${clock(first.arrives)}, change at ${placeName(view.airports, first.destination)} for ${second.id}, ${clock(second.departs)} to ${clock(second.arrives)}, ${second.departs - first.arrives} minute layover`
    : `${first.id} ${clock(first.departs)} to ${clock(first.arrives)}, direct`
  return (
    <section className="panel">
      <h2>Offer {view.quote_label}</h2>
      <p>
        Option {view.quote_label} is available: {route}. {plural(quote.party_size, 'traveller')},{' '}
        {pounds(quote.total_extra_minor)} total.
      </p>
      <p>Valid until {clock(quote.expires_at)} UTC.</p>
      <button className="main" disabled={busy} onClick={onConfirm}>
        Book option {view.quote_label} for {quote.party_size} travellers, {pounds(quote.total_extra_minor)}
      </button>
    </section>
  )
}
