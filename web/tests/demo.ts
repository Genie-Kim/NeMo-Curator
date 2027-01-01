import { expect, type Page, type APIRequestContext } from '@playwright/test'

// Check the target before any test can trigger real model calls or save a version.
export async function requireDemo({ request, page }: { request: APIRequestContext; page: Page }) {
  const overview = await (await request.get('/api/overview')).json()
  expect(overview.demo, 'Only run these tests against the isolated replay server').toBe(true)
  page.on('pageerror', (error) => {
    throw error
  })
}

export async function capture(page: Page, name: string) {
  const directory = process.env.MONITOR_SCREENSHOTS
  if (!directory) return
  await page.evaluate(() => document.fonts.ready)
  await page.waitForTimeout(380)
  await page.screenshot({ path: directory + '/' + name + '.png', animations: 'disabled' })
}
