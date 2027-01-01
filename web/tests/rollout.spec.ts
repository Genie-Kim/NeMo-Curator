import { expect, test, type Page, type Locator } from '@playwright/test'
import { capture, requireDemo } from './demo'

test.beforeEach(requireDemo)
const button = (root: Page | Locator, name: string) =>
  root.getByRole('button', { name, exact: true })

async function ports(section: Locator, first: string, last: string) {
  await section.getByLabel('입력 포트').selectOption(first)
  await section.getByLabel('출력 포트').selectOption(last)
}

test('choose two independent port pairs, grade their outputs and run the saved workflow', async ({
  page,
  request,
}) => {
  test.setTimeout(85000)
  await page.setViewportSize({ width: 1460, height: 1040 })
  const name = 'ranges-' + Date.now()
  await page.goto('/#/dataset/멀티모달-QA/flow/demo-01')
  await button(page, '파이프라인 편집').click()
  const editor = page.locator('.editor-shell')
  await button(editor, '노드 추가').click()
  const palette = page.locator('.graph-palette')
  await palette.getByLabel('삽입 위치').selectOption('check-solve')
  await button(palette, '다듬기 추가').click()
  await button(editor, '롤아웃 설정').click()
  const dialog = page.locator('.rollout-editor')
  const apply = button(dialog, '초안에 적용')
  await dialog.getByLabel('롤아웃 사용').check()
  const ranges = dialog.locator('.rollout-range')
  const first = ranges.first()
  await expect(apply).toBeDisabled()
  await first.getByLabel('입력 포트').selectOption('solve')
  await expect(apply).toBeDisabled()
  await first.getByLabel('출력 포트').selectOption('caption')
  await expect(apply).toBeDisabled()
  await first.getByLabel('출력 포트').selectOption('solve')
  await first.getByLabel('롤아웃 횟수').fill('2')
  await first.getByLabel('루브릭 1 유형').selectOption('answer')
  await expect(apply).toBeEnabled()
  await button(dialog, '구간 추가').click()
  const second = ranges.nth(1)
  await ports(second, 'solve', 'rewrite-1')
  await expect(dialog.getByRole('alert')).toContainText('겹칩니다')
  await expect(apply).toBeDisabled()
  await ports(second, 'check-solve', 'rewrite-1')
  await second.getByLabel('롤아웃 횟수').fill('2')
  await second.getByLabel('최소 점수').fill('70')
  await second.getByLabel('루브릭 1 가중치').fill('3')
  const criteria = '그림의 수치와 단위를 정확히 읽고, 계산 과정을 간결하게 설명했는지 평가하세요.'
  await second.getByLabel('루브릭 1 프롬프트').fill(criteria)
  await button(second, '루브릭 추가').click()
  await second.getByLabel('루브릭 2 유형').selectOption('answer')
  await expect(button(dialog, '구간 추가')).toBeDisabled()
  await expect(dialog.locator('.dialog-footer')).toContainText('7회')
  await second.scrollIntoViewIfNeeded()
  await capture(page, 'rollout-settings')
  await apply.click()
  await expect(editor.locator('.canvas .rollout-marker')).toHaveCount(3)
  await capture(page, 'rollout-graph')
  await button(editor, '샘플 테스트').click()
  const trial = page.locator('.trial-dialog')
  await trial.getByLabel('작업 유형').selectOption('sft')
  await trial.getByPlaceholder('샘플 ID 검색').fill('x-clocks')
  await expect(trial.locator('.trial-preview img')).toHaveCount(2)
  await expect(trial.locator('.rollout-summary')).toHaveCount(2)
  await button(trial, '1건 테스트 실행').click()
  const results = trial.locator('.updated .rollout-results')
  await expect(results).toHaveCount(2, { timeout: 25000 })
  await expect(results.locator('.chosen')).toHaveCount(2)
  await expect(results.first().locator('.chosen summary')).toContainText('100점')
  await expect(results.last().locator('.chosen summary')).toContainText('85점')
  await results.last().locator('.chosen summary').click()
  await expect(results.last().locator('.chosen p')).toContainText('150')
  await capture(page, 'rollout-comparison')
  await button(trial, '새 버전 저장').click()
  await page.getByLabel('버전 이름').fill(name)
  await button(page, '저장').click()
  const versions = page.locator('.version-list')
  await expect(versions.locator('article').first()).toContainText(name)
  const recipe = await (
    await request.get('/api/datasets/멀티모달-QA/recipe?version=' + name)
  ).json()
  expect(
    recipe.settings.pipeline.rollouts.map((s: { input: string; output: string }) => [
      s.input,
      s.output,
    ]),
  ).toEqual([
    ['solve', 'solve'],
    ['check-solve', 'rewrite-1'],
  ])
  expect(recipe.active).toBe('base')
  await button(versions, '닫기').click()
  await button(editor, '닫기').click()
  await button(page, '생성 시작').click()
  const start = page.getByRole('dialog')
  await start.getByLabel('파이프라인 버전').selectOption(name)
  await expect(start.locator('.rollout-summary')).toHaveCount(2)
  await start.getByLabel('실행 이름').fill(name)
  await start.getByLabel('입력 샘플 수').fill('1')
  await button(start, '생성 시작').click()
  await expect(page.getByLabel('실행 선택')).toHaveValue(name)
  await expect(page.locator('.detail .pill')).toHaveText('완료', { timeout: 28000 })
  await page.reload()
  await button(page, '롤아웃 2구간').click()
  await expect(page.getByRole('dialog')).toContainText(criteria)
  await button(page.getByRole('dialog'), '닫기').click()
  await page.getByText('샘플 및 결과', { exact: true }).click()
  await page.locator('tbody tr').filter({ hasText: 'SFT' }).first().click()
  await expect(page.locator('dialog .rollout-row.chosen')).toHaveCount(2)
})

test('mobile single port caption output has scoped rubrics and length boundaries', async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 })
  await page.goto('/#/dataset/이미지-캡션/flow/demo-01')
  await button(page, '파이프라인 편집').click()
  const editor = page.locator('.editor-shell')
  await button(editor, '롤아웃 설정').click()
  const dialog = page.locator('.rollout-editor')
  await dialog.getByLabel('롤아웃 사용').check()
  const section = dialog.locator('.rollout-range')
  await ports(section, 'judge_caption', 'caption')
  await expect(button(dialog, '초안에 적용')).toBeDisabled()
  await ports(section, 'caption', 'caption')
  await section.getByLabel('루브릭 1 유형').selectOption('length')
  await section.getByLabel('루브릭 1 최소 글자 수').fill('280')
  await expect(button(dialog, '초안에 적용')).toBeDisabled()
  await section.getByLabel('루브릭 1 최소 글자 수').fill('10')
  const apply = button(dialog, '초안에 적용')
  expect(await apply.evaluate((e) => e.scrollWidth - e.clientWidth)).toBeLessThanOrEqual(1)
  await capture(page, 'rollout-mobile')
  for (const root of [editor, dialog]) {
    const body = root.locator('.dialog-body').first()
    expect(await body.evaluate((e) => e.scrollWidth - e.clientWidth)).toBeLessThanOrEqual(1)
  }
  await button(dialog, '초안에 적용').click()
  await expect(editor.locator('.rollout-marker:visible').first()).toContainText('구간 1')
})
