'use client'

import { useCallback, useEffect, useRef, useState } from 'react'
import { ApiFailure, api, newKey } from './api'
import type { SessionView, ShockKind } from './api-types'

export type SessionState = {
  view: SessionView | null
  loading: boolean
  busy: boolean
  notice: string
  error: Error | null
}

let createQueue: Promise<void> = Promise.resolve()

function createSession(scenario: string, model: string) {
  const pending = createQueue.then(() => api.createSession(scenario, model))
  createQueue = pending.then(
    () => undefined,
    () => undefined,
  )
  return pending
}

export function sessionStorageKey(scenario: string, model: string) {
  return `rebooklab:${scenario}:${model}`
}

export function isMissingSession(error: unknown) {
  return error instanceof ApiFailure && error.status === 404
}

export function conflictMessage(error: unknown) {
  return error instanceof ApiFailure && error.conflict
    ? 'This session changed elsewhere. The latest session is shown.'
    : null
}

export function useSession(scenario: string, model: string, startFresh = false) {
  const [state, setState] = useState<SessionState>({
    view: null,
    loading: true,
    busy: false,
    notice: '',
    error: null,
  })
  const confirmKey = useRef<{ quote: string; key: string } | null>(null)
  const storageKey = sessionStorageKey(scenario, model)

  const refresh = useCallback(
    async (id: string) => {
      const view = await api.session(id)
      sessionStorage.setItem(storageKey, id)
      setState((prior) => ({ ...prior, view, loading: false, error: null }))
      return view
    },
    [storageKey],
  )

  const create = useCallback(
    async (notice = '') => {
      try {
        const view = await createSession(scenario, model)
        sessionStorage.setItem(storageKey, view.session_id)
        confirmKey.current = null
        setState({ view, loading: false, busy: false, notice, error: null })
        return view
      } catch (error) {
        setState((prior) => ({
          ...prior,
          loading: false,
          busy: false,
          error: error instanceof Error ? error : new Error('Session failed.'),
        }))
        throw error
      }
    },
    [model, scenario, storageKey],
  )

  useEffect(() => {
    let live = true
    async function resume() {
      const saved = startFresh ? null : sessionStorage.getItem(storageKey)
      let notice = ''
      // Always waits once: React runs effects twice in development, and only the second run may continue.
      const view = await (saved ? api.session(saved) : Promise.resolve(null)).catch((error) => {
        if (!isMissingSession(error)) throw error
        notice = 'The old session expired. A new sandbox is ready.'
        return null
      })
      if (!live) return
      if (view) setState({ view, loading: false, busy: false, notice, error: null })
      else await create(notice)
    }
    resume().catch((error: Error) => {
      if (live) setState((prior) => ({ ...prior, loading: false, error }))
    })
    return () => {
      live = false
    }
  }, [create, startFresh, storageKey])

  const mutate = useCallback(
    async (action: () => Promise<unknown>) => {
      const id = state.view?.session_id
      if (!id) return
      setState((prior) => ({ ...prior, busy: true, error: null }))
      try {
        await action()
        await refresh(id)
        setState((prior) => ({ ...prior, busy: false }))
      } catch (error) {
        const conflict = conflictMessage(error)
        if (conflict) {
          try {
            await refresh(id)
          } catch {
            /* keep the original conflict visible */
          }
          setState((prior) => ({ ...prior, busy: false, notice: conflict }))
        } else {
          setState((prior) => ({
            ...prior,
            busy: false,
            error: error instanceof Error ? error : new Error('The request failed.'),
          }))
        }
        throw error
      }
    },
    [refresh, state.view?.session_id],
  )

  const say = useCallback(
    (utterance: string) => {
      const view = state.view
      return view ? mutate(() => api.say(view.session_id, utterance)) : Promise.resolve()
    },
    [mutate, state.view],
  )
  const confirm = useCallback(
    (quoteId: string, revision: number) => {
      if (!state.view) return Promise.resolve()
      if (confirmKey.current?.quote !== quoteId) confirmKey.current = { quote: quoteId, key: newKey() }
      const key = confirmKey.current.key
      const view = state.view
      return mutate(() => api.confirm(view.session_id, quoteId, revision, key)).then(() => {
        confirmKey.current = null
      })
    },
    [mutate, state.view],
  )
  const shock = useCallback(
    (kind: ShockKind, legId?: string) => {
      if (!state.view) return Promise.resolve()
      const view = state.view
      return mutate(() => api.shock(view.session_id, { kind, leg_id: legId, checkpoint: 'before_commit' }))
    },
    [mutate, state.view],
  )
  const reset = useCallback(() => {
    const view = state.view
    return view ? mutate(() => api.reset(view.session_id)) : Promise.resolve()
  }, [mutate, state.view])
  const startOver = useCallback(() => create(), [create])
  const retry = useCallback(async () => {
    try {
      if (state.view) await refresh(state.view.session_id)
      else await create()
    } catch (error) {
      setState((prior) => ({
        ...prior,
        loading: false,
        error: error instanceof Error ? error : new Error('Session failed.'),
      }))
    }
  }, [create, refresh, state.view])
  return { ...state, say, confirm, shock, reset, startOver, retry }
}
