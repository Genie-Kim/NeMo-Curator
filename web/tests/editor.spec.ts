import { test, expect, type Page, type Locator } from '@playwright/test'

const btn = (root: Locator | Page, name: string) => root.getByRole('button', { name, exact: true })
const snap = async (page: Page, name: string) => {
  if (!process.env.MONITOR_SCREENSHOTS) return
  await page.evaluate(() => document.fonts.ready)
  await page.waitForTimeout(330)
  await page.screenshot({
    path: process.env.MONITOR_SCREENSHOTS + '/' + name + '.png',
    animations: 'disabled',
  })
}
test.beforeEach(async ({ page, request }) => {
  const overview = await (await request.get('/api/overview')).json()
  expect(overview.demo, 'Use the isolated demo only').toBe(true)
  page.on('pageerror', (e) => {
    throw e
  })
})
test('edit one node, compare a checkpoint, save, activate, roll back and reuse an inactive version', async ({
  page,
  request,
}) => {
  const name = 'editor-' + Date.now()
  const url = '/api/datasets/멀티모달-QA'
  const recipe = async () => await (await request.get(url + '/recipe')).json()
  const before = await recipe()
  expect(before.active).toBe('base')
  await page.goto('/#/dataset/멀티모달-QA/flow/demo-01')
  const modal = page.locator('.editor-shell')
  const node = page.locator('.edit-node')
  const trial = page.locator('.trial-dialog')
  const versions = page.locator('.version-list')
  const step = (text: string) =>
    modal.locator('.node-top:visible').filter({ hasText: text }).first()
  try {
    await page.locator('.node-top:visible').filter({ hasText: '풀이 생성' }).click()
    await btn(page, '활성 버전에서 이 노드 편집').click()
    const input = node.getByLabel('프롬프트 편집')
    const original = await input.inputValue()
    await input.fill('incomplete')
    await expect(node.getByRole('alert')).toContainText('필수 변수')
    await input.fill(original + '\n한 줄에 하나씩 계산해 주세요.')
    await btn(node, '모델 설정').click()
    await node.getByLabel('모델 이름').fill('preview-solve')
    await btn(node, '편집 완료').click()
    await step('입력 데이터').click()
    await node.getByLabel('동시 작업 수').fill('7')
    await btn(node, '편집 완료').click()
    await expect(step('풀이 생성').locator('..')).toContainText('preview-solve')
    await expect(step('캡션 생성').locator('..')).toContainText(before.settings.teacher.model)
    await snap(page, 'editor')
    await step('풀이 생성').click()
    await btn(node, '샘플 테스트').click()
    await trial.getByPlaceholder('샘플 ID 검색').fill('x-clocks')
    await expect(trial.locator('.trial-preview img')).toHaveCount(2)
    await btn(trial, '1건 테스트 실행').click()
    await expect(trial.locator('.candidate')).toHaveCount(2, { timeout: 15000 })
    await expect(trial.locator('.candidate').first()).toContainText('150')
    await expect(trial.locator('.updated')).toContainText('preview-solve')
    await expect(trial.locator('.updated')).toContainText('150')
    await btn(trial, '편집으로 돌아가기').click()
    await input.fill(original + '\n한 줄에 하나씩 계산해 주세요. 단위를 적어 주세요.')
    await btn(node, '샘플 테스트').click()
    await expect(trial).toContainText('테스트 후 초안이 변경')
    await btn(trial, '편집으로 돌아가기').click()
    await btn(node, '새 버전 저장').click()
    await page.getByLabel('버전 이름').fill(name)
    await page.getByLabel('변경 메모').fill('수식 단위 표기')
    await btn(page, '저장').click()
    await expect(versions.locator('article').first()).toContainText(name)
    expect((await recipe()).active).toBe('base')
    await btn(versions.locator('article').first(), '활성화').click()
    await btn(versions, '활성화 확인').click()
    await expect(versions).toBeHidden()
    const active = await recipe()
    expect(active.settings.pipeline.node_models.solve.model).toBe('preview-solve')
    expect(active.settings.teacher).toEqual(before.settings.teacher)
    expect(active.active).toBe(name)
    await btn(modal, '버전 관리').click()
    await btn(versions.locator('article').filter({ hasText: '기본 파일' }), '롤백').click()
    await btn(versions, '롤백 확인').click()
    await expect(versions).toBeHidden()
    expect((await recipe()).revision).toEqual(before.revision)
    await btn(modal, '닫기').click()
    await btn(page, '생성 시작').click()
    await page.getByLabel('파이프라인 버전').selectOption(name)
    await expect(page.getByLabel('동시 작업 수')).toHaveValue('7')
    await btn(page, '취소').click()
    await page.locator('.node-top:visible').filter({ hasText: '풀이 생성' }).click()
    await expect(page.locator('pre.prompt')).not.toContainText('한 줄에 하나씩')
  } finally {
    if ((await recipe()).active === name)
      await request.post(url + '/activate', {
        headers: { 'X-Curator': '1' },
        data: { name: 'base', expected_active: name },
      })
  }
})

test('mobile caption draft, preview input, baseline and stop', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 })
  await page.goto('/#/dataset/이미지-캡션/flow/demo-01')
  await btn(page, '파이프라인 편집').click()
  const modal = page.locator('.editor-shell')
  const node = page.locator('.edit-node')
  const trial = page.locator('.trial-dialog')
  await modal.locator('.node-top:visible').filter({ hasText: '캡션 생성' }).click()
  await snap(page, 'mobile-edit')
  await btn(node, '샘플 테스트').click()
  await trial.getByLabel('비교할 실행').selectOption('')
  await expect(trial.locator('.trial-preview img').first()).toBeVisible()
  await trial.getByRole('checkbox').check()
  await snap(page, 'mobile-select')
  await btn(trial, '1건 테스트 실행').click()
  await btn(trial, '테스트 중지').click()
  await expect(trial).toContainText('중지했습니다', { timeout: 10000 })
  await btn(trial, '샘플 선택').click()
  await trial.getByLabel('비교할 실행').selectOption('')
  await trial.getByRole('checkbox').check()
  await btn(trial, '1건 테스트 실행').click()
  await expect(trial.locator('.comparison')).toContainText('기준 버전 생성', { timeout: 23000 })
  await snap(page, 'mobile-comparison')
  for (const root of [modal, node, trial])
    expect(
      await root
        .locator('.dialog-body')
        .first()
        .evaluate((el) => el.scrollWidth - el.clientWidth),
    ).toBeLessThanOrEqual(1)
})
