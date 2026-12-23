import { expect, test } from '@playwright/test'
import {
  approval,
  bookButton,
  booked,
  composer,
  freshApproval,
  offer,
  openDesk,
  question,
  request,
  revision,
  say,
  shot,
  wrongApproval,
} from './helpers'

test('the last two seats: B, then D, then E after fresh consent', async ({ page }) => {
  await openDesk(page)
  await say(page, request)
  await expect(offer(page, 'B')).toBeVisible()
  await expect(page.getByRole('region', { name: 'Flight options' })).toContainText('RL501')
  await shot(page, 'desk-first-offer')

  await say(page, revision)
  await expect(offer(page, 'D')).toBeVisible()
  const state = page.getByRole('region', { name: 'Trip constraints' })
  await expect(state).toContainText('17:30')
  await expect(state).toContainText('£80')

  await say(page, approval)
  await expect(offer(page, 'E')).toBeVisible()
  await expect(booked(page)).toHaveCount(0)

  await say(page, question)
  await expect(booked(page)).toHaveCount(0)
  await say(page, wrongApproval)
  await expect(booked(page)).toHaveCount(0)
  await expect(offer(page, 'E')).toBeVisible()

  await say(page, freshApproval)
  await expect(booked(page)).toHaveCount(1)
  const result = page.locator('section', { has: booked(page) })
  await expect(result).toContainText('17:20')
  await expect(result).toContainText('10 minutes to spare')
  await expect(result).toContainText('£5')
  await expect(result).toContainText('Option D')
  await shot(page, 'desk-booked')
})

test('the confirm button books the named offer and works from the keyboard', async ({ page }) => {
  await openDesk(page, 'quiet-day')
  await page.getByRole('button', { name: 'Use opening suggestion' }).focus()
  await page.keyboard.press('Enter')
  await expect(composer(page)).not.toBeEmpty()
  await composer(page).focus()
  await page.keyboard.press('Enter')
  await expect(bookButton(page)).toBeEnabled()
  await bookButton(page).focus()
  await page.keyboard.press('Enter')
  await expect(booked(page)).toHaveCount(1)
})

test('an offer replaced in another tab cannot be approved from the old tab', async ({ page }) => {
  await openDesk(page)
  await say(page, request)
  await expect(offer(page, 'B')).toBeVisible()
  // A tab opened from this one shares its sandbox, as a duplicated tab does.
  const [second] = await Promise.all([
    page.waitForEvent('popup'),
    page.evaluate(() => void window.open(window.location.href)),
  ])
  await expect(offer(second, 'B')).toBeVisible()
  await say(second, revision)
  await expect(offer(second, 'D')).toBeVisible()

  await expect(offer(page, 'B')).toBeVisible()
  await bookButton(page).click()
  await expect(page.getByText('This session changed elsewhere')).toBeVisible()
  await expect(offer(page, 'D')).toBeVisible()
  await expect(booked(page)).toHaveCount(0)
})

test('a lost connection keeps the text and the session', async ({ page, context }) => {
  await openDesk(page)
  await say(page, request)
  await context.setOffline(true)
  await composer(page).fill(revision)
  await page.getByRole('button', { name: 'Send', exact: true }).click()
  await expect(page.getByRole('alert').filter({ hasText: /./ }).first()).toBeVisible()
  await expect(composer(page)).toHaveValue(revision)
  await context.setOffline(false)
  await page.getByRole('button', { name: 'Send', exact: true }).click()
  await expect(offer(page, 'D')).toBeVisible()
  await page.reload()
  await expect(offer(page, 'D')).toBeVisible()
  await expect(page.locator('.messages article')).toHaveCount(2)
})

test('a visitor cannot read or change the sandbox of another visitor', async ({ page, browser }) => {
  await openDesk(page)
  const id = await page.evaluate(() => Object.values(sessionStorage).find((value) => value.length > 8))
  expect(id).toBeTruthy()
  expect((await page.request.get(`/api/v1/sessions/${id}`)).status()).toBe(200)
  const stranger = await browser.newContext()
  const other = await stranger.newPage()
  await openDesk(other)
  expect((await other.request.get(`/api/v1/sessions/${id}`)).status()).toBe(404)
  const write = await other.request.post(`/api/v1/sessions/${id}/turns`, {
    data: { utterance: 'Yes, book it.', request_id: 'stranger-1' },
    headers: { origin: new URL(other.url()).origin },
  })
  expect(write.status()).toBe(404)
  await stranger.close()
})

test('wording the model cannot use books nothing', async ({ page }) => {
  await openDesk(page)
  for (const text of ['zxcv qwerty asdf', 'La la la, the moon is made of cheese.']) await say(page, text)
  await expect(booked(page)).toHaveCount(0)
  await expect(page.getByText(/Read as: /).first()).toBeVisible()
})

test('a changed fare before the commit needs a new approval', async ({ page }) => {
  await openDesk(page, 'price-jump')
  await page.getByRole('button', { name: 'Use opening suggestion' }).click()
  await page.getByRole('button', { name: 'Send', exact: true }).click()
  await expect(bookButton(page)).toBeEnabled()
  const before = await bookButton(page).textContent()
  await bookButton(page).click()
  await expect(page.locator('.messages article')).toHaveCount(2)
  await expect(booked(page)).toHaveCount(0)
  await expect(bookButton(page)).not.toHaveText(before ?? '')
})

test('changing one word shows how the decision changes', async ({ page }) => {
  await openDesk(page)
  await say(page, request)
  await page.getByRole('button', { name: 'Edit and compare' }).click()
  await page.getByLabel('Edited passenger message').fill(request.replace('6 pm', '7 pm'))
  await page.getByRole('button', { name: 'Run the comparison' }).click()
  await expect(page.getByRole('heading', { name: 'Edited', exact: true })).toBeVisible()
  await expect(page.getByText('Verdict changes: C.').first()).toBeVisible()
})
