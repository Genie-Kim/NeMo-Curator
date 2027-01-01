import { ChevronRight, Trophy } from 'lucide-react'
import { label } from './api'
import { judgeCount, type Rollout, type RolloutResult, type RangeResult } from './rollout'
import { registry } from './registry'
import './rollout.css'

const points = (n: number) => n.toLocaleString('ko', { maximumFractionDigits: 4 }) + '점'

function ports(spec: Pick<Rollout, 'input' | 'output'>) {
  return spec.input === spec.output
    ? label(spec.input) + ' 단일 노드'
    : label(spec.input) + ' → ' + label(spec.output)
}

export function RolloutSummary({
  ranges,
  expanded = false,
}: {
  ranges?: Rollout[]
  expanded?: boolean
}) {
  return ranges?.map((spec) => <RangeSummary key={spec.input} spec={spec} expanded={expanded} />)
}
function RangeSummary({ spec, expanded }: { spec: Rollout; expanded: boolean }) {
  const judges = judgeCount(spec)
  return (
    <details className="rollout-summary" open={expanded}>
      <summary>
        {ports(spec)} · 롤아웃 {spec.count}회 · 최소 {points(spec.min_score)} · 루브릭{' '}
        {spec.rubrics.length}개
      </summary>
      <small>
        구간의 최고점 한 건을 다음 단계에 전달합니다.{' '}
        {judges > 0 && '채점용 모델 호출은 최대 ' + spec.count * judges + '회입니다.'}
      </small>
      {spec.rubrics.map((r, i) => (
        <div key={i}>
          <b>
            {i + 1}. {registry.rubrics[r.kind]?.title}
            {r.kind === 'answer' && ' · SFT'}
          </b>{' '}
          · 가중치 {r.weight}
          {r.kind === 'judge' && r.prompt && <p>{r.prompt}</p>}
          {r.kind === 'length' && (
            <p>
              {r.min_chars != null && r.min_chars + '자 이상 '}
              {r.max_chars != null && r.max_chars + '자 이하'}
            </p>
          )}
        </div>
      ))}
    </details>
  )
}

export function RolloutResults({ result }: { result: RolloutResult }) {
  return result.rollout_ranges?.map((range) => <RolloutRanking key={range.input} range={range} />)
}
function RolloutRanking({ range }: { range: RangeResult }) {
  const { rollouts, selected_rollout: selected } = range
  if (!rollouts.length) return null
  const rows = [...rollouts].sort((a, b) => (b.score ?? -1) - (a.score ?? -1) || a.index - b.index)
  return (
    <section className="rollout-results">
      <div className="between">
        <b>
          {ports(range)} · 롤아웃 {rows.length}회
        </b>
        <small>{selected ? '선택 #' + selected : '선택된 후보 없음'}</small>
      </div>
      <small>구간 채점용 모델 호출 {range.rollout_judge_calls}회</small>
      <div className="rollout-ranking">
        {rows.map((r) => {
          const chosen = r.index === selected
          return (
            <details className={'rollout-row' + (chosen ? ' chosen' : '')} key={r.index}>
              <summary>
                <ChevronRight size={14} />
                <b>#{r.index}</b>
                {chosen ? (
                  <span className="ok">
                    <Trophy size={14} /> 선택
                  </span>
                ) : r.status === 'accepted' ? (
                  <span className="muted">통과</span>
                ) : (
                  <span className="red">{r.rejection ? label(r.rejection) : label(r.status)}</span>
                )}
                <strong>
                  {r.score != null ? points(r.score) : r.scores.length ? '집계 제외' : '미채점'}
                </strong>
              </summary>
              <div>
                {r.scores.map((s) => (
                  <div className="between" key={s.index}>
                    <span>
                      {s.index}. {registry.rubrics[s.kind]?.title} · 가중치 {s.weight}
                    </span>
                    <b>{points(s.score)}</b>
                  </div>
                ))}
                {r.text && <p>{r.text}</p>}
              </div>
            </details>
          )
        })}
      </div>
    </section>
  )
}
