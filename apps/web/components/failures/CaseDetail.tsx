'use client'

import type { CaseReplay } from '@/lib/api-types'
import { verdictSentence } from '@/lib/cases'
import { CaseConversation } from './CaseConversation'
import { CaseWorld } from './CaseWorld'
import { CaseActions } from './CaseActions'
import styles from '@/app/failures/failures.module.css'

export function CaseDetail({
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
  return (
    <section className={styles.detail}>
      <h2>Case {replay.case_id}</h2>
      <p className={styles.verdict}>{verdictSentence(replay)}</p>
      <CaseConversation replay={replay} />
      <CaseWorld replay={replay} />
      <CaseActions replay={replay} command={command} copied={copied} copy={copy} />
    </section>
  )
}
