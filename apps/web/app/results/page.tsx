import { Suspense } from 'react'
import { ResultsPage } from '@/components/results/ResultsPage'

export default function Page() {
  return (
    <Suspense fallback={<p>Loading run list</p>}>
      <ResultsPage />
    </Suspense>
  )
}
