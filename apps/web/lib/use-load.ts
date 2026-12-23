'use client'

import { useCallback, useEffect, useState } from 'react'

export type Loaded<T> = { state: 'loading' } | { state: 'ready'; data: T } | { state: 'failed'; error: Error }

/** Load something for a key and load it again on demand. An answer for an older key is ignored. */
export function useLoad<T>(key: string | null, load: () => Promise<T>): [Loaded<T>, () => void] {
  const [round, setRound] = useState(0)
  const [answer, setAnswer] = useState<{ id: string; result: Loaded<T> } | null>(null)
  const id = `${key}:${round}`

  useEffect(() => {
    if (key === null) return
    let current = true
    load().then(
      (data) => current && setAnswer({ id, result: { state: 'ready', data } }),
      (error: Error) => current && setAnswer({ id, result: { state: 'failed', error } }),
    )
    return () => {
      current = false
    }
    // `load` is a new function on every render; the key says when its result changes.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [id])

  const reload = useCallback(() => setRound((value) => value + 1), [])
  return [answer?.id === id ? answer.result : { state: 'loading' }, reload]
}
