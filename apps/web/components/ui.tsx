import type { ReactNode } from 'react'
import { ApiFailure } from '@/lib/api'
import type { Loaded } from '@/lib/use-load'

export type Tone = 'plain' | 'good' | 'bad' | 'changed'

const SIGNS: Record<Tone, string> = { plain: '', good: '✓', bad: '✕', changed: '△' }

/** A short state in words with a sign, so that colour is never the only difference. */
export function Tag({ tone = 'plain', children }: { tone?: Tone; children: ReactNode }) {
  return (
    <span className={`tag ${tone}`}>
      {SIGNS[tone] && <span aria-hidden="true">{SIGNS[tone]} </span>}
      {children}
    </span>
  )
}

export function Notice({
  tone = 'plain',
  children,
  action,
}: {
  tone?: Tone
  children: ReactNode
  action?: ReactNode
}) {
  return (
    <div className={`notice ${tone}`} role={tone === 'bad' ? 'alert' : 'status'}>
      <div>{children}</div>
      {action}
    </div>
  )
}

/** Nothing to show yet, and the command that produces it. */
export function Empty({ children, command }: { children: ReactNode; command?: string }) {
  return (
    <div className="empty">
      <p>{children}</p>
      {command && <pre>{command}</pre>}
    </div>
  )
}

/** Waiting, a failure with a way out, or the content. */
export function Load<T>({
  from,
  retry,
  children,
}: {
  from: Loaded<T>
  retry: () => void
  children: (data: T) => ReactNode
}) {
  if (from.state === 'loading') return <p className="soft">Loading</p>
  if (from.state === 'ready') return children(from.data)
  return <Failure error={from.error} retry={retry} />
}

export function Failure({ error, retry }: { error: Error; retry?: () => void }) {
  const offline = error instanceof ApiFailure && error.offline
  return (
    <Notice tone="bad" action={retry && <button onClick={retry}>Try again</button>}>
      <p>{error.message}</p>
      {offline && (
        <>
          <p>Start it from the project folder, then try again:</p>
          <pre>docker compose up -d --wait</pre>
        </>
      )}
    </Notice>
  )
}

/** A table that scrolls inside its own box on a narrow screen. */
export function Table({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="scroll" role="region" aria-label={label} tabIndex={0}>
      <table>{children}</table>
    </div>
  )
}
