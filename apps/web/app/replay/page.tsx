import { ReplayLab } from '@/components/replay/ReplayLab'
import styles from './replay.module.css'

export default function Page() {
  return (
    <div className={styles.replay}>
      <ReplayLab />
    </div>
  )
}
