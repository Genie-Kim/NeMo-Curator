import { expect, test, type Locator, type Page } from '@playwright/test'
import { capture, requireDemo } from './demo'

test.beforeEach(requireDemo)
const button = (root: Page | Locator, name: string) =>
  root.getByRole('button', { name, exact: true })

async function openSettings(page: Page, dataset: string) {
  await page.goto('/#/dataset/' + dataset + '/flow/demo-01')
  await button(page, '파이프라인 편집').click()
  const editor = page.locator('.editor-shell')
  const dialog = page.locator('.curation-editor')
  await button(editor, '배치 정제 설정').click()
  await dialog.getByLabel('배치 정제 사용').check()
  return { editor, dialog, apply: button(dialog, '초안에 적용') }
}

test('save batch settings independently of the graph and review an excluded training row', async ({
  page,
  request,
}) => {
  const name = 'curation-' + Date.now()
  const { editor, dialog, apply } = await openSettings(page, '수학23-SFT')
  await dialog.getByLabel('처리 엔진').selectOption('nemo')
  await expect(dialog).toContainText('Linux')
  await dialog.getByLabel('처리 엔진').selectOption('local')
  await dialog.getByLabel('배치 크기').fill('65537')
  await expect(apply).toBeDisabled()
  await dialog.getByLabel('배치 크기').fill('4')
  await dialog.getByLabel('샤드당 행 수').fill('50')
  await dialog.getByLabel('입력 중복 기준').selectOption('whitespace')
  await dialog.getByLabel('입력 최소 글자 수').fill('3')
  await dialog.getByLabel('입력 최대 글자 수').fill('2')
  await expect(dialog.getByRole('alert')).toContainText('최소 글자 수보다 작습니다')
  await expect(apply).toBeDisabled()
  await dialog.getByLabel('입력 최대 글자 수').fill('')
  await dialog.getByLabel('출력 중복 기준').selectOption('context')
  await dialog.getByLabel('출력 최대 글자 수').fill('1')
  await capture(page, 'curation-settings')
  await apply.click()
  await expect(editor.locator('.edit-meta')).toContainText('수정 중')
  await expect(editor.locator('.curation-summary')).toContainText('배치당 4건')
  await expect(editor.locator('.node-top:visible')).toHaveCount(5)
  await button(editor, '샘플 테스트').click()
  const trial = page.locator('.trial-dialog')
  await expect(trial).toContainText('배치 정제는 샘플 테스트와 노드 디버깅에 적용되지 않습니다.')
  await button(trial, '닫기').click()
  await button(editor, '새 버전 저장').click()
  await page.getByLabel('버전 이름').fill(name)
  await button(page, '저장').click()
  const versions = page.locator('.version-list')
  await expect(versions.locator('article').first()).toContainText(name)
  const recipe = await (await request.get('/api/datasets/수학23-SFT/recipe?version=' + name)).json()
  expect(recipe.active).toBe('base')
  expect(recipe.settings.pipeline.curation).toMatchObject({
    engine: 'local',
    batch_size: 4,
    shard_rows: 50,
    dedup_input: 'whitespace',
    dedup_output: 'context',
    min_input_chars: 3,
    max_input_chars: null,
    max_output_chars: 1,
  })
  await button(versions, '닫기').click()
  await button(editor, '닫기').click()
  await button(page, '새 실행').click()
  const start = page.getByRole('dialog')
  await start.getByLabel('파이프라인 버전').selectOption(name)
  await expect(start.locator('.curation-summary')).toContainText('1자 이하')
  await start.getByLabel('실행 이름').fill(name)
  await start.getByLabel('입력 샘플 수').fill('1')
  await button(start, '생성 시작').click()
  await expect(page.getByLabel('실행 선택')).toHaveValue(name)
  await expect(page.locator('.detail .pill')).toHaveText('완료', { timeout: 20000 })
  await page.reload()
  await expect(page.locator('.curation-summary')).toContainText('학습 데이터 0건 저장')
  await expect(page.locator('.curation-summary')).toContainText('길이 제외 1건')
  await capture(page, 'curation-run')
  await page.getByText('샘플 및 결과', { exact: true }).click()
  await page.locator('tbody tr').filter({ hasText: 'SFT' }).first().click()
  await expect(page.getByRole('dialog')).toContainText('출력 글자 수 범위를 벗어나')
})

test('mobile caption curation skips question limits, warns about text-only matches and can be disabled', async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 })
  const { editor, dialog, apply } = await openSettings(page, '이미지-캡션')
  await expect(dialog.getByLabel('입력 최소 글자 수')).toHaveCount(0)
  await dialog.getByLabel('출력 중복 기준').selectOption('text')
  await expect(dialog).toContainText('이미지나 질문이 달라도')
  await capture(page, 'curation-mobile')
  for (const root of [dialog, editor]) {
    const body = root.locator('.dialog-body').first()
    expect(await body.evaluate((e) => e.scrollWidth - e.clientWidth)).toBeLessThanOrEqual(1)
  }
  await apply.click()
  await expect(editor.locator('.curation-summary')).toContainText('문장만 일치')
  await button(editor, '배치 정제 설정').click()
  await dialog.getByLabel('배치 정제 사용').uncheck()
  await apply.click()
  await expect(editor.locator('.curation-summary')).toHaveCount(0)
  await expect(editor.locator('.edit-meta')).not.toContainText('수정 중')
})
