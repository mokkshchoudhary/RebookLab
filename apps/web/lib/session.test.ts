import { describe, expect, it } from 'vitest'
import { conflictMessage, isMissingSession, sessionStorageKey } from './session'
import { ApiFailure } from './api'

describe('session helpers', () => {
  it('isolates saved sessions by scenario and model', () => {
    expect(sessionStorageKey('last-two-seats', 'rules')).toBe('rebooklab:last-two-seats:rules')
    expect(sessionStorageKey('last-two-seats', 'rules')).not.toBe(
      sessionStorageKey('last-two-seats', 'linear'),
    )
  })

  it('recognises an expired session and a concurrent update', () => {
    expect(isMissingSession(new ApiFailure('gone', 404, 'not_found'))).toBe(true)
    expect(conflictMessage(new ApiFailure('changed', 409, 'conflict'))).toContain('changed elsewhere')
    expect(conflictMessage(new Error('offline'))).toBeNull()
  })
})
