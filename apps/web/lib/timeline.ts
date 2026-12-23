import type { OptionView } from './api-types'

export type Scale = { from: number; to: number; ticks: number[]; x: (minute: number) => number }

/** A scale in percent that covers every option and limit, rounded out to whole hours. */
export function timeScale(options: OptionView[], limits: (number | null)[]): Scale | null {
  const times = options.flatMap(({ itinerary: { legs } }) =>
    legs.flatMap((leg) => [leg.departs, leg.arrives]),
  )
  if (!times.length) return null
  times.push(...limits.filter((limit) => limit !== null))
  const from = Math.floor(Math.min(...times) / 60) * 60
  const to = Math.max(from + 60, Math.ceil(Math.max(...times) / 60) * 60)
  const step = to - from > 8 * 60 ? 120 : 60
  const ticks = []
  for (let minute = from; minute <= to; minute += step) ticks.push(minute)
  return { from, to, ticks, x: (minute) => ((minute - from) / (to - from)) * 100 }
}
