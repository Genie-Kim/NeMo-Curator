import { useEffect, useMemo, useState } from 'react'
import { History, LoaderCircle, Sparkles, Square } from 'lucide-react'
import { api, label, num } from './api'
import type { Draft } from './editor-api'
import { type RsiInput, type RsiPlan, type RsiResult, type useRsi } from './rsi-api'
import { Dialog, Notice, Wait } from './ui'
import './rsi.css'

type Session = ReturnType<typeof useRsi>
type SetupProps = {
  url: string
  draft: Draft
  demo: boolean
  issue?: string
  session: Session
  close: () => void
}

function Setup({
  url,
  draft,
  demo,
  issue,
  session,
  close,
  started,
}: SetupProps & { started: () => void }) {
  const [learn, setLearn] = useState('6')
  const [test, setTest] = useState('3')
  const request = useMemo(
    () => ({ draft, learn: Number(learn), test: Number(test) }),
    [draft, learn, test],
  )
  const [preview, setPreview] = useState<{ request: RsiInput; plan?: RsiPlan; error?: string }>()
  const valid = [request.learn, request.test].every((n) => Number.isSafeInteger(n) && n > 0)
  const plan = preview?.request === request ? preview.plan : undefined
  const error = preview?.request === request ? preview.error : ''
  useEffect(() => {
    if (!valid || issue) return
    const controller = new AbortController()
    const timer = window.setTimeout(async () => {
      try {
        const plan = await api<RsiPlan>(url + '/rsi-plan', request, controller.signal)
        if (!controller.signal.aborted) setPreview({ request, plan })
      } catch (e) {
        if (!controller.signal.aborted) setPreview({ request, error: (e as Error).message })
      }
    }, 250)
    return () => {
      controller.abort()
      clearTimeout(timer)
    }
  }, [request, url, valid, issue])

  const overBudget = plan && plan.full_search_max_calls > plan.max_calls
  const ready = plan && !overBudget && !issue && !session.pending
  return (
    <form
      onSubmit={async (e) => {
        e.preventDefault()
        if (ready && (await session.start(request))) started()
      }}
    >
      <p>
        <b>{draft.version}</b>에서 편집한 초안으로 시작합니다. AI가 학습 결과를 보고 초안 유지, 생성
        지시문 수정, 노드 변경 중 하나를 선택합니다. 수정안은 최대 두 번 시험합니다.
      </p>
      {draft.settings.pipeline.curation && (
        <Notice>배치 정제는 최적화 평가에서 제외하며 새 버전에는 설정을 그대로 저장합니다.</Notice>
      )}
      <div className="pair">
        <label>
          학습용 샘플 수
          <input
            required
            min={1}
            type="number"
            value={learn}
            disabled={session.pending}
            onChange={(e) => setLearn(e.target.value)}
          />
          <small>dev.jsonl</small>
        </label>
        <label>
          테스트용 샘플 수
          <input
            required
            min={1}
            type="number"
            value={test}
            disabled={session.pending}
            onChange={(e) => setTest(e.target.value)}
          />
          <small>holdout.jsonl</small>
        </label>
      </div>
      {issue || error ? (
        <Notice error>{issue || error}</Notice>
      ) : (
        <div className="graph-summary" role="status">
          {!valid ? (
            '각 샘플 수에 1 이상의 정수를 입력하세요.'
          ) : plan ? (
            <>
              <div className="between">
                <b>{label(plan.target)}</b>
                <strong>모델 호출 최대 {num(plan.full_search_max_calls)}회</strong>
              </div>
              <small>
                {demo
                  ? '데모에서는 저장된 응답만 사용합니다.'
                  : '실행하면 모델 사용료가 발생할 수 있습니다.'}{' '}
                테스트를 통과한 수정안만 새 버전으로 저장하며 활성 버전은 그대로 유지합니다.
              </small>
            </>
          ) : (
            '샘플과 모델 호출 수를 확인하고 있습니다…'
          )}
        </div>
      )}
      {overBudget && (
        <Notice error>호출 한도 {num(plan.max_calls)}회를 넘습니다. 샘플 수를 줄여 주세요.</Notice>
      )}
      <footer>
        <button type="button" onClick={close} disabled={session.pending}>
          취소
        </button>
        <button className="primary" disabled={!ready}>
          <Sparkles size={16} />
          {session.pending ? '시작 중…' : '최적화 실행'}
        </button>
      </footer>
    </form>
  )
}

const placement = {
  off: '추가 노드 없음',
  before_check: '규칙 검사 전 다듬기',
  after_check: '규칙 검사 후 다듬기',
  normalize: '숫자 답안 정리',
  retry: '오류별 재생성',
}
const preference = {
  ...placement,
  guidance: '생성 지시문 수정',
  remove: '추가 노드 제거',
  stop: '추가 실험 중단',
}
const signals = {
  regression: '새로 실패한 샘플 발생',
  target_blocked_before_rewrite: '실패한 샘플이 다듬기 전에 탈락',
  quality_gain: '품질 개선',
  cost_gain: '같은 품질로 호출 절감',
  no_gain: '개선 없음',
}
const stages: Record<string, string> = {
  baseline: '초안 평가 중',
  propose: '수정안 제안 중',
  evaluate: '수정안 평가 중',
  reflect: '다음 실험 선택 규칙 검토 중',
  holdout: '최종 테스트 중',
  publish: '버전 저장 중',
}

function Changes({ delta }: { delta: NonNullable<RsiResult['test']> }) {
  return (
    <div className="rsi-counts">
      <span className={delta.fixed ? 'ok' : ''}>개선 {delta.fixed}건</span>
      <span className={delta.regressed ? 'red' : ''}>새로 실패 {delta.regressed}건</span>
      <span>미해결 {delta.unresolved}건</span>
    </div>
  )
}

function Results({ result: r }: { result: RsiResult }) {
  const original = r.trials[0].placement
  const selected = r.test?.placement
  return (
    <>
      {r.version ? (
        <p className="edit-message" role="status">
          <b>{r.version}</b> 버전을 저장했습니다. 버전 관리에서 확인 후 활성화하세요.
        </p>
      ) : (
        <Notice>
          {r.outcome === 'unchanged'
            ? 'AI가 초안 유지를 선택했습니다. ' + (r.decision?.reason ?? '')
            : r.outcome === 'no_dev_gain'
              ? '학습 기준을 통과한 수정안이 없어 최종 테스트를 생략했습니다.'
              : '최종 테스트에서 개선 기준을 충족하지 못해 새 버전을 저장하지 않았습니다.'}
        </Notice>
      )}
      {r.test && r.baseline_holdout != null && r.candidate_holdout != null && (
        <section className="graph-summary">
          <div className="between">
            <h3>최종 테스트 · {r.test.total}건</h3>
            <strong>
              {r.baseline_holdout.toFixed(3)} → {r.candidate_holdout.toFixed(3)}점
            </strong>
          </div>
          {selected && (
            <small>
              {original === selected
                ? '초안 구조 유지 · ' + placement[original]
                : '구조 변경 · ' + placement[original] + ' → ' + placement[selected]}
            </small>
          )}
          {r.baseline_test && (
            <small>
              채택 {r.baseline_test.accepted}건 → {r.test.accepted}건 · 모델 호출{' '}
              {r.baseline_test.calls}회 → {r.test.calls}회
            </small>
          )}
          <Changes delta={r.test} />
        </section>
      )}
      <section>
        <div className="between">
          <h3>학습 결과 · 초안 대비</h3>
          <small>전체 모델 호출 {num(r.calls_used)}회</small>
        </div>
        {r.trials.map((trial, index) => (
          <article className="rsi-row" key={trial.name}>
            <div className="between">
              <b>
                {index ? index + '안' : '초안'} ·{' '}
                {trial.action === 'baseline'
                  ? placement[trial.placement]
                  : preference[trial.action]}
                {trial.action === 'guidance' && ' · ' + placement[trial.placement]}
                {r.test && trial.name === r.candidate && <span>테스트 대상</span>}
              </b>
              <strong>{trial.score.toFixed(3)}점</strong>
            </div>
            <small>
              채택 {trial.accepted}/{trial.total}건 · 모델 호출 {trial.calls}회
              {(trial.placement === 'normalize' || trial.placement === 'retry') &&
                ` · 노드 도달 ${trial.reached}건 · ${placement[trial.placement]} ${trial.applied}건`}
              {(trial.placement === 'before_check' || trial.placement === 'after_check') &&
                ' · 다듬기 실행 ' + trial.applied + '건'}
            </small>
            {index > 0 && (
              <>
                <Changes delta={trial} />
                {trial.reason && <p>{trial.reason}</p>}
              </>
            )}
          </article>
        ))}
        {r.rule && (
          <div className="rsi-rule">
            <b>다음 실험 추천</b> · {signals[r.rule.when]} → {preference[r.rule.prefer]}
            <p className="muted">{r.rule.reason}</p>
          </div>
        )}
      </section>
    </>
  )
}

export function RsiDialog(props: SetupProps & { versions: () => void }) {
  const { session, draft, close, versions } = props
  const { job, snapshot, pending, error, busy, stop } = session
  const [again, setAgain] = useState(false)
  return (
    <Dialog
      className="rsi-dialog"
      title="AI로 최적화"
      close={close}
      footer={
        job &&
        !busy &&
        !again && (
          <>
            <button onClick={() => setAgain(true)}>새 최적화</button>
            {job.result?.version ? (
              <button className="primary" onClick={versions}>
                <History size={15} />
                버전 관리
              </button>
            ) : (
              <button onClick={close}>편집으로 돌아가기</button>
            )}
          </>
        )
      }
    >
      {error && <Notice error>{error}</Notice>}
      {session.offline ? (
        <button onClick={session.retry}>상태 다시 확인</button>
      ) : job === undefined ? (
        <Wait />
      ) : !job || (again && !busy) ? (
        <Setup {...props} started={() => setAgain(false)} />
      ) : (
        <>
          <small>
            기준 버전 {job.version} · 학습용 {job.learn}건 · 테스트용 {job.test}건
          </small>
          {busy ? (
            <div className="trial-running" role="status">
              <LoaderCircle className="spin" size={30} />
              <h3>
                {job.attempt > 0 &&
                  (job.stage === 'evaluate' || job.stage === 'propose') &&
                  job.attempt + '안 · '}
                {job.stage === 'holdout' && (job.attempt === 1 ? '초안 · ' : '수정안 · ')}
                {stages[job.stage] || '최적화 준비 중'}
              </h3>
              <p>
                {job.state === 'stopping'
                  ? '진행 중인 요청을 마친 뒤 중지합니다.'
                  : '창을 닫아도 최적화가 계속됩니다.'}
              </p>
              <button
                className="stop"
                disabled={pending || job.state === 'stopping'}
                onClick={stop}
              >
                <Square size={14} />
                최적화 중지
              </button>
            </div>
          ) : (
            <>
              {job.error && <Notice error>{job.error}</Notice>}
              {job.state === 'stopped' && <Notice>최적화를 중지했습니다.</Notice>}
              {job.result && snapshot !== draft && (
                <Notice>
                  {snapshot
                    ? '최적화를 시작한 뒤 초안이 바뀌었습니다.'
                    : '서버에 남아 있는 최근 최적화 결과입니다.'}
                </Notice>
              )}
              {job.result && <Results result={job.result} />}
            </>
          )}
        </>
      )}
    </Dialog>
  )
}
