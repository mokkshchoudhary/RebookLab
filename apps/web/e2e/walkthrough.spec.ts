import { expect, test } from '@playwright/test'
import {
  approval,
  booked,
  evidence,
  freshApproval,
  offer,
  openDesk,
  request,
  revision,
  say,
  wrongApproval,
} from './helpers'

const size = { width: 1280, height: 800 }
test.use({ video: { mode: 'on', size }, viewport: size })

/** Records the tour of docs/demo-script.md. The pauses are for the viewer. */
test('walkthrough video', async ({ page }) => {
  test.skip(!evidence, 'recorded only when REBOOKLAB_EVIDENCE is set')
  test.setTimeout(180_000)
  const pause = (ms = 2500) => page.waitForTimeout(ms)

  await openDesk(page)
  await pause()
  for (const [text, label] of [
    [request, 'B'],
    [revision, 'D'],
    [approval, 'E'],
    [wrongApproval, 'E'],
  ]) {
    await say(page, text)
    await expect(offer(page, label)).toBeVisible()
    await pause(3500)
  }
  await say(page, freshApproval)
  await expect(booked(page)).toHaveCount(1)
  await booked(page).scrollIntoViewIfNeeded()
  await pause(4000)

  await page.goto('/replay')
  await page.getByRole('button', { name: 'Start', exact: true }).click()
  await page.getByRole('button', { name: 'Play all' }).click()
  await expect(page.getByText('6 of 6 messages sent.')).toBeVisible({ timeout: 60_000 })
  await page.getByRole('heading', { name: /^Message 1/ }).scrollIntoViewIfNeeded()
  await pause(4000)

  await page.goto('/results')
  await expect(page.getByText(/\d+ of \d+/).first()).toBeVisible()
  await pause()
  await page.mouse.wheel(0, 700)
  await pause()

  await page.goto('/failures')
  await page.getByRole('region', { name: 'Failure cases' }).getByRole('button').first().click()
  await expect(page.getByRole('heading', { name: /^Case / })).toBeVisible()
  await pause(4000)

  await page.close()
  await page.video()!.saveAs(`${evidence}/walkthrough.webm`)
})
