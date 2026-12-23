import { expect, type Page } from '@playwright/test'
import demo from '../../../fixtures/demo/last-two-seats.json' with { type: 'json' }

export const [request, revision, approval, question, wrongApproval, freshApproval] = demo.steps.map(
  (step) => step.say,
)

/** Folder for screenshots and the walkthrough. Nothing is written when it is not set. */
export const evidence = process.env.REBOOKLAB_EVIDENCE

export async function shot(page: Page, name: string, fullPage = true) {
  if (evidence) await page.screenshot({ path: `${evidence}/${name}.png`, fullPage })
}

/** The tests check the application, so they do not depend on which model is promoted. */
export const model = process.env.REBOOKLAB_E2E_MODEL ?? 'rules'

export async function openDesk(page: Page, scenario = 'last-two-seats', use = model) {
  await page.goto(`/?scenario=${scenario}&model=${use}`)
  await expect(composer(page)).toBeEnabled()
}

export function composer(page: Page) {
  return page.getByRole('textbox', { name: 'Passenger message', exact: true })
}

export async function say(page: Page, text: string) {
  const messages = page.locator('.messages article')
  const before = await messages.count()
  await composer(page).fill(text)
  await page.getByRole('button', { name: 'Send', exact: true }).click()
  await expect(messages).toHaveCount(before + 1)
}

export function offer(page: Page, label: string) {
  return page.getByRole('heading', { name: `Offer ${label}`, exact: true })
}

export function bookButton(page: Page) {
  return page.getByRole('button', { name: /^Book option/ })
}

export function booked(page: Page) {
  return page.getByRole('heading', { name: /^Booking / })
}
