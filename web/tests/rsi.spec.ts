import { expect, test, type Locator, type Page } from '@playwright/test'
import { capture, requireDemo } from './demo'

test.beforeEach(requireDemo)
const button = (root: Page | Locator, name: string) =>
  root.getByRole('button', { name, exact: true })
const job = {
  id: 'example',
  name: 'rsi-test',
  version: 'base',
  learn: 6,
  test: 3,
  state: 'running',
  stage: 'evaluate',
  attempt: 1,
}

async function open(page: Page) {
  await page.goto('/#/dataset/멀티모달-QA/flow/demo-01')
  await button(page, '파이프라인 편집').click()
  return { editor: page.locator('.editor-shell'), panel: page.locator('.rsi-dialog') }
}

// Replay has no proposal model. Intercept the entire optimization API, including reads.
test('plan the unsaved graph, review costs and inspect a validated version without activating it', async ({
  page,
}) => {
  let name = ''
  const baseline = {
    name: 'baseline',
    action: 'baseline',
    placement: 'off',
    total: 6,
    score: 2 / 3,
    accepted: 4,
    fixed: 0,
    regressed: 0,
    unresolved: 2,
    calls: 10,
    reached: 0,
    applied: 0,
  }
  const result = {
    outcome: 'validated',
    calls_used: 59,
    candidate: 'second',
    baseline_holdout: 2 / 3,
    candidate_holdout: 1,
    trials: [
      baseline,
      {
        ...baseline,
        name: 'first',
        action: 'after_check',
        placement: 'after_check',
        reason: '풀이의 근거를 보완합니다.',
        calls: 14,
        reached: 4,
        applied: 4,
      },
      {
        ...baseline,
        name: 'second',
        action: 'before_check',
        placement: 'before_check',
        reason: '규칙 검사 전에 단위를 바로잡습니다.',
        score: 1,
        accepted: 6,
        fixed: 2,
        unresolved: 0,
        calls: 18,
        reached: 6,
        applied: 6,
      },
    ],
    rule: {
      when: 'target_blocked_before_rewrite',
      prefer: 'before_check',
      reason: '먼저 탈락한 답을 다듬습니다.',
    },
    test: { total: 3, fixed: 1, regressed: 0, unresolved: 0, placement: 'before_check' },
  }
  await page.route('**/rsi**', async (route) => {
    const req = route.request()
    if (req.url().endsWith('/rsi/example'))
      return route.fulfill({
        json: { ...job, name, state: 'completed', result: { ...result, version: name } },
      })
    if (req.method() === 'GET')
      return route.fulfill({ body: 'null', contentType: 'application/json' })
    const data = req.postDataJSON()
    expect(data.draft.settings.pipeline.workers).toBe(7)
    expect(data.draft.settings.pipeline.curation.engine).toBe('local')
    if (req.url().endsWith('/rsi-plan')) {
      if (data.learn > 7)
        return route.fulfill({ status: 409, json: { error: '학습용 원본이 부족합니다.' } })
      return route.fulfill({
        json: {
          target: 'solve',
          full_search_max_calls: 8 * data.learn + 5 * data.test + 3,
          max_calls: 66,
        },
      })
    }
    expect(data).toMatchObject({ learn: 6, test: 3, name: expect.stringMatching(/^rsi-/) })
    name = data.name
    return route.fulfill({ status: 202, json: { ...job, name } })
  })
  await page.route('**/recipe?version=base', async (route) => {
    const recipe = await (await route.fetch()).json()
    recipe.versions.push({ name, source: 'rsi', created_at: Date.now() / 1000, parent: 'base' })
    await route.fulfill({ json: recipe })
  })
  const { editor, panel } = await open(page)
  await editor.locator('.react-flow__node[data-id="loading"] .node-top').click()
  await page.getByLabel('동시 작업 수').fill('7')
  await button(page.locator('.edit-node'), '편집 완료').click()
  await button(editor, '배치 정제 설정').click()
  const curation = page.locator('.curation-editor')
  await curation.getByLabel('배치 정제 사용').check()
  await button(curation, '초안에 적용').click()
  await button(editor, 'AI로 최적화').click()
  await expect(panel).toContainText('배치 정제는 최적화 평가에서 제외')
  const learn = panel.getByLabel('학습용 샘플 수')
  const run = button(panel, '최적화 실행')
  await expect(learn).toHaveValue('6')
  await expect(panel.getByLabel('테스트용 샘플 수')).toHaveValue('3')
  await expect(panel).toContainText('모델 호출 최대 66회')
  await expect(panel).toContainText('초안 유지')
  await capture(page, 'rsi-plan')
  await learn.fill('8')
  await expect(run).toBeDisabled()
  await expect(panel.getByRole('alert')).toContainText('원본이 부족')
  await learn.fill('7')
  await expect(panel.getByRole('alert')).toContainText('호출 한도')
  await expect(run).toBeDisabled()
  await learn.fill('6')
  expect(name).toBe('')
  await run.click()
  await expect(panel).toContainText('수정안 평가 중')
  await expect(panel).toContainText('전체 모델 호출 59회')
  await expect(panel).toContainText('0.667 → 1.000점')
  await expect(panel).toContainText('개선 2건')
  await expect(panel).toContainText('검사 전 다듬기')
  await expect(panel).toContainText('새로 실패 0건')
  await expect(panel).toContainText('다듬기 실행 4건')
  await expect(panel).toContainText('구조 변경 · 추가 노드 없음 → 규칙 검사 전 다듬기')
  await expect(panel).toContainText('실패한 샘플이 다듬기 전에 탈락 → 규칙 검사 전 다듬기')
  await capture(page, 'rsi-results')
  await button(panel, '버전 관리').click()
  const versions = page.locator('.version-list')
  await expect(versions.locator('.is-active')).toContainText('base')
  await expect(
    button(versions.locator('article').filter({ hasText: name }), '활성화'),
  ).toBeVisible()
})

test('reopen a pending optimization on mobile, stop it and retain the current draft', async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 })
  let stopped = false
  await page.route('**/rsi**', async (route) => {
    if (route.request().url().endsWith('/stop')) {
      expect(route.request().method()).toBe('POST')
      stopped = true
      return route.fulfill({ json: { ...job, state: 'stopping' } })
    }
    return route.fulfill({ json: stopped ? { ...job, state: 'stopped' } : job })
  })
  const { editor, panel } = await open(page)
  await button(editor, '최적화 진행 중').click()
  await button(panel, '닫기').click()
  await expect(button(editor, '샘플 테스트')).toBeDisabled()
  await button(editor, '최적화 진행 중').click()
  await button(panel, '최적화 중지').click()
  await expect(panel).toContainText('최적화를 중지했습니다.')
  await expect(button(panel, '버전 관리')).toHaveCount(0)
  await button(panel, '편집으로 돌아가기').click()
  await expect(button(editor, '샘플 테스트')).toBeEnabled()
  expect(
    await editor
      .locator('.dialog-body')
      .first()
      .evaluate((el) => el.scrollWidth - el.clientWidth),
  ).toBeLessThanOrEqual(1)
})

test('show the latest unsuccessful run without labeling a rejected candidate as tested', async ({
  page,
}) => {
  const trials = ['baseline', 'after_check'].map((action, index) => ({
    action,
    name: action,
    placement: index ? action : 'off',
    total: 6,
    accepted: 4,
    score: 2 / 3,
    calls: 10,
    fixed: 0,
    regressed: 0,
    unresolved: 2,
    reached: 0,
    applied: 0,
  }))
  await page.route('**/rsi', (route) =>
    route.fulfill({
      json: {
        ...job,
        state: 'completed',
        result: {
          trials,
          outcome: 'no_dev_gain',
          candidate: 'after_check',
          version: null,
          calls_used: 22,
        },
      },
    }),
  )
  const { editor, panel } = await open(page)
  await button(editor, 'AI로 최적화').click()
  await expect(panel).toContainText('최종 테스트를 생략했습니다.')
  await expect(panel).not.toContainText('테스트 대상')
  await expect(button(panel, '버전 관리')).toHaveCount(0)
})

const unchanged = {
  ...job,
  state: 'completed',
  result: {
    trials: [
      {
        name: 'baseline',
        action: 'baseline',
        placement: 'off',
        total: 6,
        accepted: 6,
        score: 1,
        calls: 12,
      },
    ],
    outcome: 'unchanged',
    decision: { action: 'stop', reason: '모든 샘플이 통과했습니다.' },
    candidate: null,
    version: null,
    calls_used: 13,
  },
}

test('reconnecting to a different job does not attach it to the current draft', async ({ page }) => {
  let started = false
  await page.route('**/rsi**', (route) => {
    const request = route.request()
    if (request.url().endsWith('/rsi-plan'))
      return route.fulfill({ json: { target: 'solve', full_search_max_calls: 60, max_calls: 66 } })
    if (request.method() === 'POST') {
      started = true
      return route.fulfill({ status: 202, json: job })
    }
    if (request.url().endsWith('/rsi/example'))
      return route.fulfill({ status: 404, json: { error: '이전 작업이 없습니다.' } })
    if (!started) return route.fulfill({ body: 'null', contentType: 'application/json' })
    return route.fulfill({ json: { ...unchanged, id: 'different' } })
  })
  const { editor, panel } = await open(page)
  await button(editor, 'AI로 최적화').click()
  await button(panel, '최적화 실행').click()
  await expect(panel.getByRole('alert')).toContainText('이전 작업이 없습니다.')
  await button(panel, '상태 다시 확인').click()
  await expect(panel).toContainText('서버에 남아 있는 최근 최적화 결과입니다.')
  await expect(panel.getByRole('alert')).toHaveCount(0)
})

test('the agent can keep the baseline without testing or saving a new version', async ({
  page,
}) => {
  await page.route('**/rsi', (route) => route.fulfill({ json: unchanged }))
  const { editor, panel } = await open(page)
  await button(editor, 'AI로 최적화').click()
  await expect(panel).toContainText('초안 유지를 선택했습니다. 모든 샘플이 통과했습니다.')
  await expect(panel).toContainText('전체 모델 호출 13회')
  await expect(panel).not.toContainText('최종 테스트')
  await expect(panel.locator('.rsi-row')).toHaveCount(1)
  await expect(button(panel, '버전 관리')).toHaveCount(0)
})

test('show calls saved when the agent removes a node without changing quality', async ({
  page,
}) => {
  const baseline = {
    name: 'baseline',
    action: 'baseline',
    placement: 'before_check',
    total: 6,
    accepted: 6,
    score: 1,
    calls: 18,
    applied: 6,
    fixed: 0,
    regressed: 0,
    unresolved: 0,
  }
  const removed = {
    ...baseline,
    name: 'first',
    action: 'remove',
    placement: 'off',
    calls: 12,
    applied: 0,
  }
  await page.route('**/rsi', (route) =>
    route.fulfill({
      json: {
        ...job,
        state: 'completed',
        result: {
          trials: [baseline, removed],
          outcome: 'validated',
          candidate: 'first',
          version: 'cheaper',
          calls_used: 47,
          baseline_holdout: 1,
          candidate_holdout: 1,
          rule: { when: 'cost_gain', prefer: 'stop', reason: '모두 통과했습니다.' },
          baseline_test: { ...baseline, total: 3, accepted: 3, calls: 9, applied: 3 },
          test: { ...removed, total: 3, accepted: 3, calls: 6 },
        },
      },
    }),
  )
  const { editor, panel } = await open(page)
  await button(editor, 'AI로 최적화').click()
  await expect(panel).toContainText('구조 변경 · 규칙 검사 전 다듬기 → 추가 노드 없음')
  await expect(panel).toContainText('채택 3건 → 3건 · 모델 호출 9회 → 6회')
  await expect(panel).toContainText('같은 품질로 호출 절감 → 추가 실험 중단')
})

test('report prompt-only decisions separately from the recommended option and actual edits', async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 })
  const baseline = {
    name: 'baseline',
    action: 'baseline',
    placement: 'off',
    total: 6,
    accepted: 3,
    score: 0.5,
    calls: 9,
    fixed: 0,
    regressed: 0,
    unresolved: 3,
  }
  const trials = [
    baseline,
    { ...baseline, name: 'first', action: 'guidance', reason: '숫자 표기 방식을 명확히 합니다.' },
    {
      ...baseline,
      name: 'second',
      action: 'normalize',
      placement: 'normalize',
      score: 5 / 6,
      accepted: 5,
      calls: 11,
      fixed: 2,
      unresolved: 1,
      reached: 6,
      applied: 2,
    },
  ]
  await page.route('**/rsi', (route) =>
    route.fulfill({
      json: {
        ...job,
        state: 'completed',
        result: {
          trials,
          outcome: 'validated',
          candidate: 'second',
          version: 'tested',
          calls_used: 41,
          rule: { when: 'no_gain', prefer: 'retry', reason: '오류가 있을 때만 다시 생성합니다.' },
          baseline_holdout: 1 / 3,
          candidate_holdout: 2 / 3,
          test: { total: 3, placement: 'normalize', fixed: 1, regressed: 0, unresolved: 1 },
        },
      },
    }),
  )
  const { editor, panel } = await open(page)
  await button(editor, 'AI로 최적화').click()
  await expect(panel).toContainText('구조 변경 · 추가 노드 없음 → 숫자 답안 정리')
  await expect(panel).toContainText('1안 · 생성 지시문 수정 · 추가 노드 없음')
  await expect(panel).toContainText('노드 도달 6건 · 숫자 답안 정리 2건')
  await expect(panel).toContainText('다음 실험 추천 · 개선 없음 → 오류별 재생성')
  await expect(panel.locator('.rsi-row').last()).toContainText('테스트 대상')
  expect(await panel.evaluate((el) => el.scrollWidth - el.clientWidth)).toBeLessThanOrEqual(1)
  await capture(page, 'rsi-optional')
})

test('insert SFT repairs, preserve model settings and leave fixed instructions read-only', async ({
  page,
}) => {
  const { editor } = await open(page)
  const palette = page.locator('.graph-palette')
  const node = (id: string) => editor.locator('.react-flow__node[data-id="' + id + '"]')
  const form = page.locator('.edit-node')
  await button(editor, '노드 추가').click()
  await button(palette, '숫자 답안 정리 추가').click()
  await expect(node('normalize-answer')).toContainText('Local')
  await node('normalize-answer').locator('.node-top').click()
  await expect(form).toContainText('모델을 호출하지 않습니다.')
  await expect(form.getByLabel('프롬프트 편집')).toHaveCount(0)
  await button(form, '편집 완료').click()
  await button(editor, '실행 취소').click()
  await button(editor, '노드 추가').click()
  await button(palette, '오류별 재생성 추가').click()
  await expect(node('retry-solve')).toContainText('Teacher')
  await node('retry-solve').locator('.node-top').click()
  await expect(form.getByLabel('프롬프트 편집')).toHaveCount(0)
  await expect(form).toContainText('한 번 다시 생성합니다.')
  await form.getByLabel('모델 이름').fill('demo-retry')
  await button(form, '편집 완료').click()
  await expect(node('retry-solve')).toContainText('demo-retry')
  await button(editor, '노드 추가').click()
  await expect(button(palette, '오류별 재생성 추가')).toBeDisabled()
})
