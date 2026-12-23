import type { CaseReplay } from '@/lib/api-types'
import { developmentCase, saveLines } from '@/lib/cases'
import styles from '@/app/failures/failures.module.css'

export function CaseActions({
  replay,
  command,
  copied,
  copy,
}: {
  replay: CaseReplay
  command: string
  copied: boolean
  copy: () => void
}) {
  const firstMessage = replay.turns.find((item) => item.turn.source === 'text')?.turn.utterance ?? ''
  const params = new URLSearchParams({
    text: firstMessage,
    model: replay.result.model_id,
    run: replay.run_id,
    case: replay.case_id,
  })
  return (
    <>
      <h3>Reproduce this case</h3>
      <pre>{command}</pre>
      <div className={styles.actions}>
        <button onClick={copy}>Copy command</button>
        <span role="status">{copied ? 'Command copied.' : ''}</span>
      </div>
      <h3>Try this wording on the live desk</h3>
      <p>
        This starts a new development case. The stored case stays unchanged.{' '}
        <a className={styles.replayLink} href={`/?${params}`}>
          Open the live desk with the first passenger message
        </a>
        .
      </p>
      <p>
        To edit the whole conversation and its labels, save it and open the file on the{' '}
        <a href="/review">Case review</a> page. The file names this case as its source and is excluded from
        training and scores.
      </p>
      <button
        onClick={() => {
          const fork = developmentCase(replay)
          saveLines(`${fork.id}.jsonl`, [fork])
        }}
      >
        Save as a development case
      </button>
    </>
  )
}
