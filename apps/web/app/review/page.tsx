import { Suspense } from 'react'
import { ReviewWorkspace } from '@/components/review/ReviewWorkspace'
import styles from './review.module.css'

export default function ReviewPage() {
  return (
    <Suspense fallback={<p>Loading case review</p>}>
      <section className={styles.page}>
        <h1>Case review</h1>
        <p>Review the labels in a local JSONL file. Nothing is uploaded.</p>
        <ReviewWorkspace />
      </section>
    </Suspense>
  )
}
