import { useEffect, useRef, useState } from 'react'
import { Clock3, ChevronRight, GitCompare, History, FileInput } from 'lucide-react'
import { label, num } from './api'
import { CopyText, Notice, Pill } from './ui'
import type { DebugResult, Inspect, Output, Step } from './debug-api'
import { RolloutResults } from './Rollouts'

const elapsed = (ms: number) => (ms < 1000 ? Math.round(ms) + ' ms' : (ms / 1000).toFixed(2) + '초')
const checks = {
  visual: '시각 근거',
  logic: '논리',
  coverage: '요구 충족',
  standalone: '독립성',
  passed: '규칙 검사',
} as const

// Match the exporter's handling of explanations ending with the final answer.
function candidateText({ text, explanation, answer }: Output) {
  if (text) return text
  const body = explanation?.trimEnd() || ''
  if (!answer || body === answer || body.endsWith('\n' + answer)) return body
  return body ? body + '\n' + answer : answer
}

function OutputView({ value }: { value: Output }) {
  const text = candidateText(value)
  return (
    <>
      {text && <p className="debug-text">{text}</p>}
      <div className="trial-checks">
        {(Object.keys(checks) as (keyof typeof checks)[]).map(
          (k) =>
            value[k] != null && (
              <span key={k} className={value[k] ? 'pass' : 'fail'}>
                {checks[k]} {value[k] ? '✓' : '×'}
              </span>
            ),
        )}
        {value.checks?.map((c) => {
          const issues = [
            !c.visible && '시각 근거',
            !c.covered && '내용 누락',
            !c.position_matches && '위치 불일치',
          ].filter(Boolean)
          return (
            <span key={c.condition_id} className={issues.length ? 'fail' : 'pass'}>
              조건 {c.condition_id} · {issues.length ? issues.join(', ') : '일치 ✓'}
            </span>
          )
        })}
      </div>
    </>
  )
}

function Prompt({ step }: { step: Step }) {
  return step.prompt ? (
    <details className="debug-prompt">
      <summary>실행 프롬프트 · 비공개 참조와 근거는 숨김</summary>
      <pre>{step.prompt}</pre>
    </details>
  ) : null
}

function NodeOutput({ step }: { step: Step }) {
  const u = step.usage
  return (
    <>
      <div className="debug-metrics">
        <b>{step.model || '로컬 처리'}</b>
        {step.attempt > 0 && <span>{step.attempt}차</span>}
        {step.elapsed_ms != null && (
          <span>
            <Clock3 size={13} /> {elapsed(step.elapsed_ms)}
          </span>
        )}
        {u?.total_tokens != null && <span>{num(u.total_tokens)} 토큰</span>}
        {u?.input_tokens != null && <span>입력 {num(u.input_tokens)} 토큰</span>}
        {u?.output_tokens != null && <span>출력 {num(u.output_tokens)} 토큰</span>}
        {u?.cost_usd != null && (
          <span>
            {u.cost_usd.toLocaleString('en-US', {
              style: 'currency',
              currency: 'USD',
              maximumFractionDigits: 6,
            })}
          </span>
        )}
      </div>
      {step.error && <Notice error>{step.error}</Notice>}
      {step.rejection && <strong className="red">{label(step.rejection)}</strong>}
      {step.output && <OutputView value={step.output} />}
      <Prompt step={step} />
    </>
  )
}

function Card({ after, step, empty }: { after?: boolean; step?: Step | null; empty: string }) {
  const body = step?.output
  const text = body && (candidateText(body) || JSON.stringify(body, null, 2))
  return (
    <article className={'candidate ' + (after ? 'debug-after updated' : 'debug-before')}>
      <div className="between">
        <h3>{after ? '새 결과' : '기존 결과'}</h3>
        {text && <CopyText text={text} />}
      </div>
      {step ? <NodeOutput step={step} /> : <p className="muted">{empty}</p>}
    </article>
  )
}

const tabs = [
  { key: 'compare', name: '결과 비교', icon: GitCompare },
  { key: 'input', name: '노드 입력', icon: FileInput },
  { key: 'trace', name: '실행 기록', icon: History },
]

export function DebugResults({
  info,
  result,
  stale,
  isolated,
}: {
  info: Inspect
  result?: DebugResult
  stale: boolean
  isolated: boolean
}) {
  const [tab, setTab] = useState('compare')
  const summary = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (result && !stale && window.innerWidth <= 750)
      summary.current?.scrollIntoView({ block: 'start' })
  }, [result, stale])
  const before = result ? result.before : info.before
  const after = result?.after
  const skipped = result && !after
  return (
    <>
      {result && (
        <div className="between debug-summary" role="status" ref={summary}>
          <div className="actions">
            <Pill state={result.status} />
            <b>모델 호출 {num(result.calls)}회</b>
            <small>{elapsed(result.elapsed_ms)}</small>
          </div>
          <small>{result.steps.map((s) => label(s.id)).join(' → ')}</small>
        </div>
      )}
      {result && stale && (
        <Notice>편집 전 결과입니다. 변경한 초안을 실행해 다시 비교하세요.</Notice>
      )}
      {skipped && (
        <Notice>
          앞 단계에서 작업이 끝났습니다. 실행 기록에서 마지막 단계의 판정을 확인하세요.
        </Notice>
      )}
      <div className="switch debug-tabs">
        {tabs.map(({ key, name, icon: Icon }) => (
          <button
            key={key}
            aria-pressed={tab === key}
            disabled={key === 'trace' && !result}
            className={tab === key ? 'selected' : ''}
            onClick={() => setTab(key)}
          >
            <Icon size={15} />
            {name}
          </button>
        ))}
      </div>
      {tab === 'compare' && (
        <>
          <div className="comparison">
            <Card
              step={before}
              empty="비교할 기존 출력이 없습니다. 첫 실행 후 입력을 고정하고 다시 실행할 수 있습니다."
            />
            <Card
              after
              step={after}
              empty={
                skipped
                  ? '이 노드에 도달하지 못했습니다.'
                  : '실행하면 선택한 노드의 새 출력이 표시됩니다.'
              }
            />
          </div>
          {before && after && JSON.stringify(before.input) !== JSON.stringify(after.input) && (
            <Notice>
              두 실행에 사용된 직전 후보가 다릅니다. 같은 후보로 비교하려면 입력을 고정하세요.
            </Notice>
          )}
          {result && <RolloutResults result={result} />}
        </>
      )}
      {tab === 'input' && (
        <div className="debug-inputs">
          <b>다음 실행에 사용할 입력</b>
          {!isolated ? (
            <p className="muted">선택한 샘플에서 시작해 각 단계의 후보를 새로 만듭니다.</p>
          ) : info.input ? (
            <OutputView value={info.input} />
          ) : (
            <p className="muted">
              {info.node === info.nodes[0]
                ? '선택한 샘플의 원본 입력을 사용합니다.'
                : '이전 노드의 출력이 필요합니다.'}
            </p>
          )}
          {before?.input && (
            <details>
              <summary>기존 결과에 사용한 후보</summary>
              <OutputView value={before.input} />
            </details>
          )}
          {after?.input && (
            <details>
              <summary>새 결과에 사용한 후보</summary>
              <OutputView value={after.input} />
            </details>
          )}
        </div>
      )}
      {tab === 'trace' && result && (
        <div className="debug-trace">
          {!!result.rollout_ranges?.length && (
            <small>
              각 구간에서 선택된 후보의 노드 기록입니다. 선택에 실패한 구간은 대표 시도를
              표시합니다. 호출 횟수는 모든 롤아웃과 채점을 포함합니다.
            </small>
          )}
          {result.steps.map((s, i) => (
            <details className="debug-step" key={i}>
              <summary>
                <ChevronRight size={16} />
                <b>{label(s.id)}</b>
                <small>{s.attempt}차</small>
                <span className={s.error || s.rejection ? 'red' : 'ok'}>
                  {s.error ? '오류' : s.rejection ? '반려' : '완료'}
                </span>
                {s.elapsed_ms != null && <small>{elapsed(s.elapsed_ms)}</small>}
              </summary>
              <section>
                <b>노드 입력</b>
                {s.input ? <OutputView value={s.input} /> : <p className="muted">원본 샘플</p>}
                <b>노드 출력</b>
                <NodeOutput step={s} />
              </section>
            </details>
          ))}
        </div>
      )}
      <small className="muted">토큰과 비용은 모델이 사용량을 제공한 경우에만 표시합니다.</small>
    </>
  )
}
