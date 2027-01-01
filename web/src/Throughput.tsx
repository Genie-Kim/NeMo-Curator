import { useState } from 'react'
import { ChartColumnIncreasing } from 'lucide-react'
import { useData, num, date, label } from './api'
import { Select } from './ui'
type Bucket = { accepted: number; rejected: number; failed: number }
type Series = { start: number; end: number; buckets: Bucket[] }
const total = (b: Bucket) => b.accepted + b.rejected + b.failed
const parts = ['accepted', 'rejected', 'failed'] as const

function span(seconds: number) {
  if (seconds < 1) return num(Math.round(seconds * 1000)) + 'ms'
  if (seconds < 60) return +seconds.toFixed(1) + '초'
  if (seconds < 3600) return +(seconds / 60).toFixed(1) + '분'
  return +(seconds / 3600).toFixed(1) + '시간'
}
export function Throughput({
  url,
  period,
  revision,
}: {
  url: string
  period: number
  revision: number
}) {
  const [window, setWindow] = useState(0)
  const [index, select] = useState<number>()
  const { data } = useData<Series>(
    url + '/throughput?window=' + window,
    period ? 4500 : 0,
    revision,
  )
  const view = data?.buckets || []
  const high = Math.max(1, ...view.map(total))
  const delta = data ? data.end - data.start : 0
  const hovered = index == null ? null : view[index]
  const values =
    hovered ||
    view.reduce(
      (a, b) => ({
        accepted: a.accepted + b.accepted,
        rejected: a.rejected + b.rejected,
        failed: a.failed + b.failed,
      }),
      { accepted: 0, rejected: 0, failed: 0 },
    )
  return (
    <div className="chart">
      <div className="between">
        <h3>
          <ChartColumnIncreasing size={17} />
          처리 이력
        </h3>
        <Select
          value={window}
          aria-label="집계 기간"
          onChange={(e) => setWindow(Number(e.target.value))}
        >
          <option value={0}>전체 기간</option>
          <option value={600}>마지막 10분</option>
          <option value={3600}>마지막 1시간</option>
        </Select>
      </div>
      <div className="legend actions">
        {parts.map((k) => (
          <span key={k}>
            <i className={'dot ' + k} />
            {label(k)} <b>{num(values[k])}</b>
          </span>
        ))}
        {index != null && hovered && (
          <small>
            +{span((delta * index) / view.length)} ~ +{span((delta * (index + 1)) / view.length)}
          </small>
        )}
      </div>
      <div className="bars" onMouseLeave={() => select(undefined)}>
        {view.map((b, i) => (
          <div
            className="bar"
            key={i}
            onMouseEnter={() => select(i)}
            onClick={() => select(i === index ? undefined : i)}
            aria-label={parts.map((k) => label(k) + ' ' + num(b[k])).join(', ')}
          >
            {parts.map((k) => (
              <i key={k} className={'dot ' + k} style={{ height: (b[k] / high) * 100 + '%' }} />
            ))}
          </div>
        ))}
      </div>
      <div className="between">
        <small>{date(data?.start, true)}</small>
        <small>{span(delta)} 동안 처리한 건수 · 재개 전 실패 포함</small>
        <small>{date(data?.end, true)}</small>
      </div>
    </div>
  )
}
