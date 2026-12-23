import type { Airport, DialogueState, SlotDiff } from '@/lib/api-types'
import { changed, SLOT_NAMES, SLOT_ORDER, slotText } from '@/lib/format'
import { Table, Tag } from '@/components/ui'

/** What the agent holds true about the trip, and what the last message changed. */
export function StateTable({
  state,
  diff,
  airports,
}: {
  state: DialogueState
  diff: SlotDiff[]
  airports: Airport[]
}) {
  return (
    <Table label="Trip constraints">
      <caption>Trip constraints, revision {state.revision}</caption>
      <thead>
        <tr>
          <th scope="col">Constraint</th>
          <th scope="col">Now</th>
          <th scope="col">Last message</th>
        </tr>
      </thead>
      <tbody>
        {SLOT_ORDER.map((slot) => {
          const step = diff.find((item) => item.slot === slot)
          const moved = step && changed(step)
          return (
            <tr key={slot}>
              <th scope="row">{SLOT_NAMES[slot]}</th>
              <td className={state.slots[slot] ? undefined : 'soft'}>
                {slotText(slot, state.slots[slot], airports)}
              </td>
              <td>
                {moved ? (
                  <Tag tone="changed">
                    {step.before ? `was ${slotText(slot, step.before, airports)}` : 'new'}
                  </Tag>
                ) : (
                  <span className="soft">{state.slots[slot] ? 'unchanged' : ''}</span>
                )}
              </td>
            </tr>
          )
        })}
      </tbody>
    </Table>
  )
}
