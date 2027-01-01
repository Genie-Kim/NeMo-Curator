import { label, num, type MeterTotals, type ModelCall, type Run } from './api'
import './usage.css'

function duration(ms: number) {
  if (ms < 1000) return Math.round(ms) + 'ms'
  return (ms / 1000).toLocaleString('ko', { maximumFractionDigits: 2 }) + '초'
}

function usd(amount: number) {
  if (amount > 0 && amount < 0.000001) return '<$0.000001'
  return '$' + amount.toLocaleString('en', { minimumFractionDigits: 2, maximumFractionDigits: 6 })
}

function reported(metrics: MeterTotals, field: keyof MeterTotals['reported']) {
  const value = metrics[field]
  if (value == null) return '—'
  const counted = metrics.reported[field]
  const amount = field === 'cost_usd' ? usd(value) : num(value)
  return counted < metrics.calls ? amount + ` (${counted}/${metrics.calls}회)` : amount
}

export function CallDetails({ calls }: { calls: ModelCall[] }) {
  return calls.map((call, i) => (
    <small key={i} className={call.failed ? 'red' : undefined}>
      {calls.length > 1 && `#${i + 1} · `}
      {call.failed && '실패 · '}
      {duration(call.elapsed_ms)}
      {call.total_tokens != null && ' · ' + num(call.total_tokens) + ' 토큰'}
      {call.cost_usd != null && ' · ' + usd(call.cost_usd)}
    </small>
  ))
}

export function UsageSummary({ usage }: { usage: Run['usage'] }) {
  if (!usage?.tracked) return null
  const { totals, by_node, cost_per_accepted_usd: perAccepted } = usage
  return (
    <details className="usage-report">
      <summary>
        <b>노드별 사용량</b>
        <span>모델 호출 {num(totals.calls)}회</span>
        <span>총 토큰 {reported(totals, 'total_tokens')}</span>
        <span>보고 비용 {reported(totals, 'cost_usd')}</span>
        {perAccepted != null && <span>채택당 {usd(perAccepted)}</span>}
      </summary>
      <p>
        {usage.partial_history && '일부 이전 실행 기록은 집계에서 빠졌습니다. '}
        종료된 호출만 집계합니다. — 는 미제공 값이며 괄호는 해당 값을 보고한 호출 수입니다.
      </p>
      <div className="overflow">
        <table aria-label="노드별 모델 사용량">
          <thead>
            <tr>
              <th>노드</th>
              <th>호출</th>
              <th>실패</th>
              <th>평균 시간</th>
              <th>입력 토큰</th>
              <th>출력 토큰</th>
              <th>총 토큰</th>
              <th>보고 비용</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(by_node).map(([node, item]) => (
              <tr key={node}>
                <td>{label(node)}</td>
                <td>{num(item.calls)}</td>
                <td>{num(item.errors)}</td>
                <td>{duration(item.elapsed_ms / item.calls)}</td>
                <td>{reported(item, 'input_tokens')}</td>
                <td>{reported(item, 'output_tokens')}</td>
                <td>{reported(item, 'total_tokens')}</td>
                <td>{reported(item, 'cost_usd')}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </details>
  )
}
