import { defineConfig, devices } from '@playwright/test'

/** The tests drive a running stack. They start nothing, so they check the same build a visitor gets. */
export default defineConfig({
  testDir: './e2e',
  outputDir: './test-results',
  timeout: 90_000,
  expect: { timeout: 20_000 },
  workers: 1,
  retries: 0,
  reporter: [['list'], ['json', { outputFile: 'test-results/results.json' }]],
  use: {
    ...devices['Desktop Chrome'],
    baseURL: process.env.REBOOKLAB_WEB_URL ?? 'http://127.0.0.1:3200',
    viewport: { width: 1360, height: 900 },
    trace: 'retain-on-failure',
  },
})
