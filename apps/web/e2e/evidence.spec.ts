import { readFile } from 'node:fs/promises'
import { expect, test } from '@playwright/test'
import { composer, openDesk, request, say, shot } from './helpers'

const PAGES = ['/', '/replay', '/results', '/failures', '/models', '/review']

test('two models can be replayed side by side', async ({ page }) => {
  await page.goto('/replay')
  await page.getByRole('button', { name: 'Start', exact: true }).click()
  await page.getByRole('button', { name: 'Play all' }).click()
  await expect(page.getByText('6 of 6 messages sent.')).toBeVisible({ timeout: 60_000 })
  await shot(page, 'replay-lab')
})

test('the promoted model answers the opening message, right or wrong', async ({ page }) => {
  await openDesk(page, 'last-two-seats', 'default')
  await say(page, request)
  await shot(page, 'desk-promoted-model')
})

test('a failed case can be opened, inspected and tried again on the desk', async ({ page }) => {
  await page.goto('/failures')
  const table = page.getByRole('region', { name: 'Failure cases' })
  await expect(table).toBeVisible()
  await shot(page, 'failure-explorer', false)
  await table.getByRole('button').first().click()
  await expect(page.getByRole('heading', { name: /^Case / })).toBeVisible()
  await expect(page.getByRole('region', { name: /^Read against meant/ }).first()).toBeVisible()
  await shot(page, 'failure-case')
  const [saved] = await Promise.all([
    page.waitForEvent('download'),
    page.getByRole('button', { name: 'Save as a development case' }).click(),
  ])
  const review = await page.context().newPage()
  await review.goto('/review')
  await review.getByLabel('Choose a JSONL file').setInputFiles({
    name: saved.suggestedFilename(),
    mimeType: 'application/x-ndjson',
    buffer: await readFile(await saved.path()),
  })
  await expect(review.getByText('1 case loaded. 0 problems found.')).toBeVisible()
  await expect(review.getByText(/taken from a stored run/)).toBeVisible()
  await review.close()
  await page.getByRole('button', { name: 'Back to the list' }).click()
  await expect(table).toBeVisible()
  await table.getByRole('button').first().click()
  await page.getByRole('link', { name: /live desk with the first passenger message/ }).click()
  await expect(composer(page)).not.toBeEmpty()
  await expect(page.getByText(/new development case/)).toBeVisible()
})

test('two real runs can be compared', async ({ page }) => {
  const { runs }: { runs: { run_id: string; dataset_fingerprint: string }[] } = await (
    await page.request.get('/api/v1/runs')
  ).json()
  const first = runs.find((run) =>
    runs.some((item) => item !== run && item.dataset_fingerprint === run.dataset_fingerprint),
  )
  test.skip(!first, 'needs two stored runs on the same data')
  const second = runs.find(
    (item) => item !== first && item.dataset_fingerprint === first!.dataset_fingerprint,
  )!
  await page.goto(`/results?run=${first!.run_id}&compare=${second.run_id}`)
  const table = page.getByRole('region', { name: 'Run comparison' })
  await expect(table).toContainText(first!.run_id)
  await expect(table).toContainText(second.run_id)
  await expect(table).toContainText('%')
})

test('results show denominators and intervals', async ({ page }) => {
  await page.goto('/results')
  await expect(page.getByRole('heading', { level: 1 })).toBeVisible()
  await expect(page.getByText(/\d+ of \d+/).first()).toBeVisible()
  await shot(page, 'results', false)
  await shot(page, 'results-full')
})

test('no stored runs gives an instruction, not an empty table', async ({ page }) => {
  await page.route('**/api/v1/runs', (route) => route.fulfill({ json: { runs: [] } }))
  await page.goto('/results')
  await expect(page.getByText(/rebooklab evaluate/)).toBeVisible()
  await page.goto('/failures')
  await expect(page.getByText(/rebooklab evaluate/)).toBeVisible()
})

test('a stopped API is named and can be retried', async ({ page }) => {
  await page.route('**/api/v1/**', (route) => route.abort())
  await page.goto('/')
  const retry = page.getByRole('button', { name: /again|retry/i }).first()
  await expect(retry).toBeVisible()
  await page.unroute('**/api/v1/**')
  await retry.click()
  await expect(composer(page)).toBeEnabled()
})

test('every page fits a narrow screen', async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 812 })
  for (const path of PAGES) {
    await page.goto(path)
    await expect(page.getByRole('heading', { level: 1 }).or(composer(page)).first()).toBeVisible()
    await page.waitForLoadState('networkidle')
    const overflow = await page.evaluate(
      () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
    )
    expect(overflow, `${path} is wider than the screen`).toBeLessThanOrEqual(0)
  }
  await openDesk(page)
  await say(page, request)
  await shot(page, 'mobile-desk')
})
