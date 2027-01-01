import { expect, test, type Locator, type Page } from '@playwright/test'
import { capture, requireDemo } from './demo'

test.beforeEach(requireDemo)
const button = (root: Page | Locator, name: string) =>
  root.getByRole('button', { name, exact: true })
async function open(page: Page) {
  await page.goto('/#/dataset/멀티모달-QA/flow/demo-01')
  await button(page, '파이프라인 편집').click()
  const editor = page.locator('.editor-shell')
  const node = (id: string) => editor.locator('.react-flow__node[data-id="' + id + '"]')
  const edge = (id: string) => editor.locator('.react-flow__edge[data-id="' + id + '"]')
  const palette = page.locator('.graph-palette')
  await expect(button(editor, '노드 추가')).toBeVisible()
  return { editor, node, edge, palette }
}

test('rewire ports, edit a new node, compare and reopen an immutable graph', async ({
  page,
  request,
}) => {
  const name = 'graph-' + Date.now()
  const { editor, node, edge, palette } = await open(page)
  await button(editor, '노드 추가').click()
  await palette.getByLabel('삽입 위치').selectOption('solve')
  await capture(page, 'workflow-add')
  await button(palette, '다듬기 추가').click()
  await expect(edge('solve:rewrite-1')).toBeVisible()
  await node('rewrite-1').locator('.node-top').click()
  const form = page.locator('.edit-node')
  const custom = 'Retain every unit and verify every measurement against the image.'
  await form.getByLabel('프롬프트 편집').fill(custom)
  await button(form, '모델 설정').click()
  await form.getByLabel('모델 이름').fill('demo-rewrite')
  await button(form, '편집 완료').click()
  await expect(node('rewrite-1')).toContainText('demo-rewrite')

  await node('rewrite-1').hover()
  await button(node('rewrite-1'), '다듬기 1 뒤로 이동').click()
  await expect(edge('check-solve:rewrite-1')).toBeVisible()
  await button(editor, '실행 취소').click()
  await expect(edge('solve:rewrite-1')).toBeVisible()
  await button(editor, '다시 실행').click()
  await expect(edge('check-solve:rewrite-1')).toBeVisible()
  await node('rewrite-1').hover()
  await button(node('rewrite-1'), '다듬기 1 삭제').click()
  await expect(node('rewrite-1')).toHaveCount(0)
  await expect(edge('check-solve:judge_solution')).toBeVisible()
  await button(editor, '실행 취소').click()
  await expect(node('rewrite-1')).toContainText('demo-rewrite')

  // A horizontal SVG path has a zero-height DOM box despite its wide hit area.
  const source = node('check-solve').locator('.react-flow__handle-right')
  const target = node('rewrite-1').locator('.react-flow__handle-left')
  await source.hover()
  const left = (await source.boundingBox())!
  const right = (await target.boundingBox())!
  await page.mouse.move((left.x + left.width + right.x) / 2, left.y + left.height / 2, { steps: 5 })
  await expect(edge('check-solve:rewrite-1').locator('.react-flow__edge-interaction')).toHaveCount(
    1,
  )
  await page.mouse.down()
  await page.mouse.up()
  await expect(palette).toBeVisible()
  await button(palette, '연결 끊기').click()
  await expect(button(editor, '새 버전 저장')).toBeDisabled()
  await expect(button(editor, '샘플 테스트')).toBeDisabled()
  await expect(editor.getByRole('alert')).toBeVisible()
  await source.dragTo(target, { steps: 15 })
  await expect(edge('check-solve:rewrite-1')).toBeVisible()
  await expect(button(editor, '새 버전 저장')).toBeEnabled()

  await button(editor, '노드 추가').click()
  await palette.getByLabel('삽입 위치').selectOption('rewrite-1')
  await button(palette, '추가 검수 추가').click()
  await expect(edge('rewrite-1:review-1')).toBeVisible()
  // Persist a custom layout independently of the order of operations.
  const dragged = node('review-1')
  await expect.poll(async () => (await dragged.boundingBox())!.width).toBeLessThan(145)
  await dragged.hover()
  const before = await dragged.boundingBox()
  await page.mouse.move(before!.x + 30, before!.y + 30)
  await page.mouse.down()
  await page.mouse.move(before!.x + 30, before!.y - 4, { steps: 10 })
  await page.mouse.up()
  await expect.poll(async () => (await dragged.boundingBox())!.y).toBeLessThan(before!.y - 10)
  await node('review-1').hover()
  await capture(page, 'workflow')
  await node('review-1').locator('.node-top').click()
  await button(form, '샘플 테스트').click()
  const trial = page.locator('.trial-dialog')
  await expect(trial.getByLabel('작업 유형')).toHaveValue('sft')
  await trial.getByPlaceholder('샘플 ID 검색').fill('x-clocks')
  await expect(trial.locator('.trial-preview img')).toHaveCount(2)
  await button(trial, '1건 테스트 실행').click()
  await expect(trial.locator('.updated .trial-path').first()).toContainText(
    '풀이 생성 → 풀이 규칙 검사 → 다듬기 1 → 추가 검수 1 → 풀이 검수',
    { timeout: 18000 },
  )
  await expect(trial.locator('.updated')).toContainText('luna-replay-teacher → demo-rewrite')
  await capture(page, 'workflow-trial')
  await button(trial, '새 버전 저장').click()
  await page.getByLabel('버전 이름').fill(name)
  await button(page, '저장').click()
  const versions = page.locator('.version-list')
  const version = versions.locator('article').filter({ hasText: name })
  await expect(version).toContainText('노드 7개')
  const recipe = await (
    await request.get('/api/datasets/멀티모달-QA/recipe?version=' + name)
  ).json()
  expect(recipe.active).toBe('base')
  expect(recipe.settings.pipeline.workflow.nodes).toContainEqual(
    expect.objectContaining({
      id: 'rewrite-1',
      prompt: custom,
      model: expect.objectContaining({ model: 'demo-rewrite' }),
    }),
  )
  expect(
    recipe.settings.pipeline.workflow.nodes.find((n: { id: string }) => n.id === 'review-1').y,
  ).toBeLessThan(0)
  await button(versions.locator('article').filter({ hasText: '기본 파일' }), '불러오기').click()
  await expect(node('rewrite-1')).toHaveCount(0)
  await button(editor, '버전 관리').click()
  await button(version, '불러오기').click()
  await expect(edge('rewrite-1:review-1')).toBeVisible()
  await node('rewrite-1').locator('.node-top').click()
  await expect(form.getByLabel('프롬프트 편집')).toHaveValue(custom)
  await button(form, '편집 완료').click()
  await button(editor, '닫기').click()
  await button(page, '생성 시작').click()
  const start = page.getByRole('dialog')
  await start.getByLabel('파이프라인 버전').selectOption(name)
  await expect(start.locator('.graph-summary')).toContainText('다듬기 1 → 추가 검수 1')
  await start.getByLabel('실행 이름').fill(name)
  await start.getByLabel('입력 샘플 수').fill('1')
  await button(start, '생성 시작').click()
  await expect(page.getByLabel('실행 선택')).toHaveValue(name)
  await expect(page.locator('.detail .pill')).toHaveText('완료', { timeout: 22000 })
  await page.reload()
  await page.locator('.react-flow__node[data-id="rewrite-1"] .node-top').click()
  await expect(page.locator('pre.prompt')).toHaveText(custom)
  await button(page.getByRole('dialog'), '닫기').click()
  await page.getByText('타임라인', { exact: true }).click()
  await page.getByLabel('단계 필터').selectOption('review-1')
  await expect(page.locator('.tick.review-1').first()).toBeVisible()
})

test('mobile single graph requires one generator and supports reordering without dragging', async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 })
  const { editor, palette } = await open(page)
  page.on('dialog', (dialog) => dialog.accept())
  await button(editor, '풀이 생성 삭제').click()
  await expect(button(editor, '샘플 테스트')).toBeDisabled()
  await expect(button(editor, '새 버전 저장')).toBeDisabled()
  await button(editor, '노드 추가').click()
  await expect(button(palette, '캡션 생성 추가')).toHaveCount(0)
  await button(palette, '풀이 생성 추가').click()
  await expect(button(editor, '샘플 테스트')).toBeEnabled()
  await button(editor, '노드 추가').click()
  await button(palette, '추가 검수 추가').click()
  await button(editor, '노드 추가').click()
  await button(palette, '다듬기 추가').click()
  await button(editor, '다듬기 1 뒤로 이동').click()
  await expect(editor.locator('.compact-step:visible .node-top b')).toHaveText([
    '입력 데이터',
    '풀이 생성',
    '추가 검수 1',
    '다듬기 1',
    '결과 저장',
  ])
  await editor.locator('.compact-step:visible').filter({ hasText: '다듬기 1' }).click()
  const node = page.locator('.edit-node')
  await button(node, '출력 프로필').click()
  await button(node, '프로필 추가').click()
  await button(node, '프로필 추가').click()
  await expect(node.getByLabel('풀이 길이')).toBeVisible()
  await expect(node.getByLabel('캡션 길이')).toHaveCount(0)
  await expect(node.getByLabel('편집할 프로필').locator('option')).toHaveCount(2)
  await button(node, '샘플 테스트').click()
  const trial = page.locator('.trial-dialog')
  await expect(trial.getByLabel('초안 프로필')).toHaveValue('')
  await expect(trial.getByLabel('초안 프로필').locator('option:checked')).toHaveText(
    '샘플별 자동 선택',
  )
  await button(trial, '닫기').click()
  await button(node, '편집 완료').click()
  await capture(page, 'workflow-mobile')
  const body = editor.locator('.dialog-body').first()
  expect(await body.evaluate((e) => e.scrollWidth - e.clientWidth)).toBeLessThanOrEqual(1)
  await button(editor, '기본 구성 복원').click()
  await expect(editor.locator('.compact-step:visible .node-top b')).toHaveText([
    '입력 데이터',
    '풀이 생성',
    '규칙 검사',
    '풀이 검수',
    '결과 저장',
  ])
})
