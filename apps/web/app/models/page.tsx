import { Suspense } from 'react'
import { ModelCards } from '@/components/models/ModelCards'
import styles from './models.module.css'

export default function ModelsPage() {
  return (
    <Suspense fallback={<p>Loading models</p>}>
      <section className={styles.page}>
        <h1>Models and data</h1>
        <p>Model cards and dataset fingerprints from completed local runs.</p>
        <ModelCards />
      </section>
    </Suspense>
  )
}
