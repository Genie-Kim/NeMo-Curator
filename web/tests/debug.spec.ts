import { test, expect, type Locator, type Page } from '@playwright/test'
import { capture, requireDemo } from './demo'

test.beforeEach(requireDemo)
const button = (root: Page | Locator, name: string) =>
  root.getByRole('button', { name, exact: true })

async function execute(dialog: Locator, mode: string, calls: number, nodes: string) {
  await button(dialog, mode).click()
  await button(dialog, '실행').click()
  const summary = dialog.locator('.debug-summary')
  await expect(summary).toContainText('모델 호출 ' + calls + '회', { timeout: 20000 })
  await expect(summary.locator('small').last()).toHaveText(nodes)
}

test('debug one pinned judge on a checkpoint and reuse a changed prompt without regenerating', async ({
  page,
}) => {
  test.setTimeout(60000)
  await page.goto('/#/dataset/멀티모달-QA/flow/demo-01')
  await button(page, '파이프라인 편집').click()
  const editor = page.locator('.editor-shell')
  await editor.locator('.react-flow__node[data-id="judge_solution"] .node-top').click()
  const node = page.locator('.edit-node')
  const dialog = page.locator('.debug-dialog')
  await button(node, '노드 디버깅').click()
  await dialog.getByPlaceholder('샘플 ID 검색').fill('x-clocks')
  await expect(dialog.locator('.trial-preview img')).toHaveCount(2)
  await button(dialog, '이 샘플 선택').click()
  await expect(dialog.getByLabel('실행 노드')).toHaveValue('judge_solution')
  await expect(dialog.locator('.debug-before')).toContainText('시각 근거')
  await button(dialog, '입력 고정').click()
  await expect(button(dialog, 'Run All')).toBeDisabled()
  await expect(dialog.getByLabel('실행 노드')).toBeDisabled()
  await button(dialog, '노드 입력').click()
  const input = await dialog.locator('.debug-inputs .debug-text').first().innerText()
  expect(input).toContain('150')
  await button(dialog, '프롬프트 편집').click()
  const prompt = node.getByLabel('프롬프트 편집')
  const marker = 'Check the two clock readings independently.'
  await prompt.fill((await prompt.inputValue()) + '\n' + marker)
  await button(node, '노드 디버깅').click()
  await expect(button(dialog, '고정 해제')).toBeVisible()
  await execute(dialog, 'Run Node', 1, '풀이 검수')
  await expect(dialog.locator('.debug-before')).toContainText('시각 근거')
  await expect(dialog.locator('.debug-after')).toContainText('시각 근거')
  await capture(page, 'debug-judge')
  await dialog.locator('.debug-after summary').click()
  await expect(dialog.locator('.debug-after pre')).toContainText(marker)
  await expect(dialog.locator('.debug-after pre')).not.toContainText('"evidence"')
  await button(dialog, '노드 입력').click()
  await expect(dialog.locator('.debug-inputs .debug-text').first()).toHaveText(input)
  await button(dialog, '실행 기록').click()
  await expect(dialog.locator('.debug-step')).toHaveCount(1)
  await button(dialog, '고정 해제').click()
  await dialog.getByLabel('실행 노드').selectOption('check-solve')
  await execute(dialog, 'Run Node', 0, '풀이 규칙 검사')
  await execute(dialog, 'Run From Node', 1, '풀이 규칙 검사 → 풀이 검수')
  await execute(dialog, 'Run To Node', 1, '풀이 생성 → 풀이 규칙 검사')
  await execute(dialog, 'Run All', 2, '풀이 생성 → 풀이 규칙 검사 → 풀이 검수')
  await button(dialog, '실행 기록').click()
  await expect(dialog.locator('.debug-step')).toHaveCount(3)
  await capture(page, 'debug-steps')
})

test('mobile train selection requires an input for a downstream node and can pin a prefix', async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 })
  await page.goto('/#/dataset/이미지-캡션/flow/demo-01')
  await button(page, '파이프라인 편집').click()
  const editor = page.locator('.editor-shell')
  const dialog = page.locator('.debug-dialog')
  await button(editor, '노드 디버깅').click()
  // Select a different source first, including when the suite runs a second time.
  await button(dialog, '이 샘플 선택').click()
  await button(dialog, '입력 고정').click()
  await expect(button(dialog, '샘플 변경')).toBeDisabled()
  await button(dialog, '고정 해제').click()
  await button(dialog, '샘플 변경').click()
  await dialog.getByLabel('비교할 실행').selectOption('')
  await dialog.getByLabel('작업 유형').selectOption('comparative')
  await dialog.getByPlaceholder('샘플 ID 검색').fill('p-support')
  await expect(dialog.locator('.trial-preview img')).toHaveCount(2)
  await button(dialog, '이 샘플 선택').click()
  await dialog.getByLabel('실행 노드').selectOption('check-caption')
  await button(dialog, 'Run Node').click()
  await expect(button(dialog, '실행')).toBeDisabled()
  await expect(dialog).toContainText('입력 캐시')
  await execute(dialog, 'Run To Node', 1, '캡션 생성 → 캡션 규칙 검사')
  await button(dialog, '입력 고정').click()
  await expect(button(dialog, 'Run Node')).toHaveAttribute('aria-pressed', 'true')
  await execute(dialog, 'Run Node', 0, '캡션 규칙 검사')
  await capture(page, 'debug-mobile')
  for (const root of [editor, dialog]) {
    const body = root.locator('.dialog-body').first()
    expect(await body.evaluate((e) => e.scrollWidth - e.clientWidth)).toBeLessThanOrEqual(1)
  }
})
