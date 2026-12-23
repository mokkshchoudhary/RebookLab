'use client'

import { Suspense } from 'react'
import { Desk } from '@/components/desk/Desk'
import styles from './desk.module.css'

export default function Page() {
  return (
    <div className={styles.desk}>
      <Suspense fallback={<p role="status">Loading the live desk.</p>}>
        <Desk />
      </Suspense>
    </div>
  )
}
