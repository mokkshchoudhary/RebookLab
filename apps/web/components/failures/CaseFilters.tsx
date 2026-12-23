import { useState } from 'react'
import { splitName, words } from '@/lib/format'
import type { FailureStage, RunManifest, Tag } from '@/lib/api-types'
import styles from '@/app/failures/failures.module.css'

const stages: FailureStage[] = [
  'none',
  'candidate',
  'parsing',
  'planning',
  'approval',
  'tool',
  'recovery',
  'interaction',
]
const tags: Tag[] = [
  'revision',
  'correction',
  'negation',
  'strict_deadline',
  'price_change',
  'seat_loss',
  'cancelled_connection',
  'expired_quote',
  'tool_timeout',
  'response_lost',
  'ambiguous_reply',
  'conditional_consent',
  'indirect_confirmation',
  'per_person_budget',
  'irrelevant_number',
  'typo',
  'impossible',
  'withdrawn',
  'counterfactual',
  'handoff',
]

export function CaseFilters({
  manifest,
  runs,
  values,
  change,
}: {
  manifest: RunManifest
  runs: RunManifest[]
  values: Record<string, string>
  change: (key: string, value: string) => void
}) {
  return (
    <div className={styles.filters}>
      <Select
        label="Run"
        required
        value={manifest.run_id}
        options={runs.map((item) => [item.run_id, `${item.title}, ${item.run_id}`])}
        change={(value) => change('run', value)}
      />
      <Select
        label="Model"
        value={values.model}
        options={manifest.models.map((item) => [item.model_id, item.model_id])}
        change={(value) => change('model', value)}
      />
      <Select
        label="Policy"
        value={values.policy}
        options={manifest.policies.map((item) => [item, item])}
        change={(value) => change('policy', value)}
      />
      <Select
        label="Split"
        value={values.split}
        options={manifest.splits.map((item) => [item, words(splitName(item))])}
        change={(value) => change('split', value)}
      />
      <Select
        label="Stage"
        value={values.stage}
        options={stages.map((item) => [item, words(item)])}
        change={(value) => change('stage', value)}
      />
      <Select
        label="Tag"
        value={values.tag}
        options={tags.map((item) => [item, words(item)])}
        change={(value) => change('tag', value)}
      />
      <Select
        label="Outcome"
        value={values.outcome}
        options={[
          ['failed', 'Failed'],
          ['all', 'Failed and right'],
        ]}
        required
        change={(value) => change('outcome', value)}
      />
      <Select
        label="Transcript"
        value={values.stored}
        options={[
          ['stored', 'Stored'],
          ['any', 'Stored or not'],
        ]}
        required
        change={(value) => change('stored', value)}
      />
      <Search key={values.search} value={values.search} change={(value) => change('q', value)} />
    </div>
  )
}

/** Searches when the field is left or Enter is pressed: every search reads all cases of the run. */
function Search({ value, change }: { value: string; change: (value: string) => void }) {
  const [text, setText] = useState(value)
  const search = () => text !== value && change(text.trim())
  return (
    <label>
      Case id contains
      <input
        value={text}
        onChange={(event) => setText(event.target.value)}
        onBlur={search}
        onKeyDown={(event) => event.key === 'Enter' && search()}
      />
    </label>
  )
}

function Select({
  label,
  required = false,
  value,
  options,
  change,
}: {
  label: string
  required?: boolean
  value: string
  options: string[][]
  change: (value: string) => void
}) {
  return (
    <label>
      {label}
      <select value={value} onChange={(event) => change(event.target.value)}>
        {!required && <option value="">Any</option>}
        {options.map(([key, title]) => (
          <option key={key} value={key}>
            {title}
          </option>
        ))}
      </select>
    </label>
  )
}
