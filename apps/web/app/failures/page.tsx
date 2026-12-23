import { Suspense } from 'react'
import { FailureExplorer } from '@/components/failures/FailureExplorer'
import styles from './failures.module.css'

export default function FailuresPage() {
  return (
    <Suspense fallback={<p>Loading failures</p>}>
      <section className={styles.page}>
        <h1>Failure explorer</h1>
        <p>Open a case to see what the model read, what was meant and what happened to the booking.</p>
        <FailureExplorer />
      </section>
    </Suspense>
  )
}
