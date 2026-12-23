'use client'

import { useState } from 'react'

export function Composer({
  opening,
  initialText,
  disabled,
  finished,
  onSend,
  onStartOver,
}: {
  opening: string
  initialText?: string
  disabled: boolean
  finished: boolean
  onSend: (text: string) => Promise<boolean>
  onStartOver: () => void
}) {
  const [text, setText] = useState(initialText ?? '')
  const [sending, setSending] = useState(false)
  async function send() {
    const message = text.trim()
    if (!message || sending || disabled) return
    setSending(true)
    try {
      if (await onSend(message)) setText('')
    } finally {
      setSending(false)
    }
  }
  if (finished)
    return (
      <p>
        The session is finished. <button onClick={onStartOver}>Start over</button>
      </p>
    )
  return (
    <form
      onSubmit={(event) => {
        event.preventDefault()
        void send()
      }}
    >
      {!disabled && (
        <button type="button" className="link opening" onClick={() => setText(opening)}>
          Use opening suggestion
        </button>
      )}
      <label>
        Passenger message
        <textarea
          maxLength={500}
          rows={3}
          value={text}
          disabled={disabled || sending}
          onChange={(event) => setText(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === 'Enter' && !event.shiftKey) {
              event.preventDefault()
              void send()
            }
          }}
        />
      </label>
      <div className="controls">
        <button className="main" disabled={disabled || sending || !text.trim()} type="submit">
          Send
        </button>
        {(disabled || sending) && <span role="status">Waiting for the agent.</span>}
      </div>
    </form>
  )
}
