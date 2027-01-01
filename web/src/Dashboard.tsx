import { useState } from 'react'
import {
  ChevronRight,
  Database,
  CircleCheck,
  Activity,
  Filter,
  Play,
  History,
  ChevronLeft,
  Clock3,
} from 'lucide-react'
import {
  type Dataset,
  type Run,
  busy,
  num,
  done,
  date,
  framework,
  kindName,
  label,
  pageUrl,
  percent,
} from './api'
import { Empty, Glyph, Launch, Pill, Progress, SearchBox, Select } from './ui'

function Ring({ ratio, green = false }: { ratio: number; green?: boolean }) {
  const n = 48
  return (
    <svg
      className={'ring ' + (green ? 'green' : '')}
      width="80"
      height="80"
      viewBox="0 0 80 80"
      aria-hidden="true"
    >
      {Array.from({ length: n }, (_, i) => (
        <line
          key={i}
          x1={40}
          y1={4}
          x2={40}
          y2={13}
          stroke={i < Math.round(n * ratio) ? 'currentColor' : 'var(--line)'}
          strokeLinecap="round"
          strokeWidth={3}
          transform={`rotate(${(360 * i) / n} 40 40)`}
        />
      ))}
      {green ? <CircleCheck x={27} y={27} size={26} /> : <Activity x={27} y={27} size={26} />}
    </svg>
  )
}
function Metrics({ datasets }: { datasets: Dataset[] }) {
  const runs = datasets.flatMap((d) => d.runs.slice(0, 1))
  const finished = runs.reduce((t, r) => t + done(r), 0),
    total = runs.reduce((t, r) => t + r.total, 0)
  const sum = (key: 'accepted' | 'rejected' | 'failed') =>
    runs.reduce((t, r) => t + r.counts[key], 0)
  const pass = sum('accepted'),
    reviewed = pass + sum('rejected')
  return (
    <div className="metrics">
      <section>
        <div>
          <h3>전체 데이터셋</h3>
          <strong>{num(datasets.length)}</strong>
          <p>
            <span className="dot" />
            생성 중 <b>{num(runs.filter(busy).length)}</b>
            <i />
            실행 전 <b>{datasets.length - runs.length}</b>
          </p>
        </div>
        <svg width="86" height="86" viewBox="0 0 86 86" className="stack" aria-hidden="true">
          <defs>
            <linearGradient id="plane" x2="0.8" y2="1">
              <stop stopColor="#a99aff" />
              <stop offset="1" stopColor="#6554f5" />
            </linearGradient>
          </defs>
          {[2, 1, 0].map((i) => (
            <g key={i} transform={`translate(0 ${i * 13})`}>
              <path
                d="M8 27v5q0 2 3 4l28 15q4 2 8 0l28-15q3-2 3-4v-5"
                fill={['#5646e9', '#9486fc', '#c3bbff'][i]}
              />
              <path
                d="M11 23 39 8q4-2 8 0l28 15q6 3 0 7L47 45q-4 2-8 0L11 30q-6-4 0-7"
                fill={['url(#plane)', '#b7aaff', '#dfdaff'][i]}
              />
            </g>
          ))}
        </svg>
      </section>
      <section>
        <div>
          <h3>처리한 작업</h3>
          <strong>
            {num(finished)} <small>/ {num(total)}</small>
          </strong>
          <p>
            전체 진행률 <b>{percent(finished, total)}</b>
          </p>
        </div>
        <Ring ratio={total ? finished / total : 0} />
      </section>
      <section title="검수를 마친 작업 중 채택된 비율입니다. 요청 실패는 제외합니다.">
        <div>
          <h3>검수 채택률</h3>
          <strong>{percent(pass, reviewed)}</strong>
          <p>
            채택 <b>{num(pass)}</b>
            <i />
            반려 <b>{num(sum('rejected'))}</b>
            <i />
            실패 <b className={sum('failed') ? 'red' : ''}>{num(sum('failed'))}</b>
          </p>
        </div>
        <Ring ratio={reviewed ? pass / reviewed : 0} green />
      </section>
    </div>
  )
}

type Entry = { ds: Dataset; run?: Run }
export function Dashboard({
  datasets,
  history,
  launch,
}: {
  datasets: Dataset[]
  history: boolean
  launch?: () => void
}) {
  const [query, setQuery] = useState(''),
    [filter, setFilter] = useState(''),
    [page, setPage] = useState(0)
  const entries: Entry[] = history
    ? datasets.flatMap((ds) => ds.runs.map((run) => ({ ds, run })))
    : datasets.map((ds) => ({ ds, run: ds.runs[0] }))
  const view = entries
    .filter(({ ds, run }) => {
      if (filter && (filter === 'running' ? !busy(run) : filter !== (run?.state || 'idle')))
        return false
      return [ds.name, run?.name, run?.teacher, ds.config?.teacher.model]
        .join(' ')
        .toLowerCase()
        .includes(query.toLowerCase().trim())
    })
    .sort(
      (a, b) =>
        Number(busy(b.run)) - Number(busy(a.run)) ||
        (b.run?.updated_at || 0) - (a.run?.updated_at || 0),
    )
  const pages = Math.ceil(view.length / 12),
    p = Math.max(0, Math.min(page, pages - 1))
  return (
    <>
      <div className="heading">
        <h1>{history ? '실행 기록' : '대시보드'}</h1>
        {launch && (
          <Launch
            onClick={launch}
            disabled={!datasets.some((d) => d.config && !d.runs.some(busy))}
          />
        )}
      </div>
      {!history && <Metrics datasets={datasets} />}
      <section className="panel">
        <div className="tools between">
          <h2>
            {history ? (
              <>
                <History />
                전체 실행
              </>
            ) : (
              <>데이터셋 현황</>
            )}{' '}
            <small className="counter">{num(view.length)}</small>
          </h2>
          <div className="actions">
            <SearchBox
              placeholder={history ? '데이터셋 또는 실행 검색' : '데이터셋 검색'}
              text={query}
              change={(s) => {
                setQuery(s)
                setPage(0)
              }}
            />
            <Select
              icon={Filter}
              aria-label="상태 필터"
              value={filter}
              onChange={(e) => {
                setFilter(e.target.value)
                setPage(0)
              }}
            >
              <option value="">모든 상태</option>
              {['running', 'completed', 'stopped', 'error', ...(history ? [] : ['idle'])].map(
                (k) => (
                  <option key={k} value={k}>
                    {label(k)}
                  </option>
                ),
              )}
            </Select>
          </div>
        </div>
        {!view.length ? (
          <Empty
            title={
              entries.length
                ? '검색 결과가 없습니다'
                : history
                  ? '아직 실행 기록이 없습니다'
                  : '등록된 데이터셋이 없습니다'
            }
          >
            {!datasets.length && (
              <>
                <p>작업 공간을 만든 뒤 train.jsonl과 이미지를 추가하세요.</p>
                <code>vlm-curator dataset init datasets/my-project --kind mixed</code>
              </>
            )}
          </Empty>
        ) : (
          <div className="overflow">
            <table className="datasets">
              <thead>
                <tr>
                  <th>{history ? '실행 / 데이터셋' : '데이터셋'}</th>
                  <th>상태</th>
                  <th>진행률</th>
                  <th>생성 모델</th>
                  <th>채택률</th>
                  <th>{history ? '시작 시각' : '최근 업데이트'}</th>
                  <th aria-label="상세 보기" />
                </tr>
              </thead>
              <tbody>
                {view.slice(p * 12, p * 12 + 12).map(({ ds, run }) => {
                  const c = run?.counts,
                    href = pageUrl(ds.name, history ? run?.name : '')
                  return (
                    <tr
                      key={href}
                      onClick={() => {
                        location.hash = href
                      }}
                    >
                      <td>
                        <a href={href} className="identity" onClick={(e) => e.stopPropagation()}>
                          <Glyph kind={ds.kind} />
                          <div>
                            <b>{history ? run?.name : ds.name}</b>
                            <small>{history ? ds.name : kindName(ds.kind)}</small>
                          </div>
                        </a>
                      </td>
                      <td>
                        <Pill state={run?.state || (ds.error ? 'error' : 'idle')} />
                      </td>
                      <td>{run?.total ? <Progress run={run} /> : <em>—</em>}</td>
                      <td className="model">
                        <b>{run?.teacher || ds.config?.teacher.model || '—'}</b>
                        <small>{framework(run?.backend || ds.config?.pipeline.backend)}</small>
                      </td>
                      <td>
                        {c ? percent(c.accepted, c.accepted + c.rejected) : '—'}
                        {!!c?.failed && <small className="red">실패 {c.failed}건</small>}
                      </td>
                      <td className="muted">{date(history ? run?.started_at : run?.updated_at)}</td>
                      <td>
                        <ChevronRight size={17} />
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        )}
        <div className="panel-foot between">
          <span>
            {history ? (
              <>
                <Clock3 size={14} />
                최근 실행순
              </>
            ) : (
              <>
                <Database size={14} />
                데이터셋별 최신 실행 기준
              </>
            )}
          </span>
          {pages > 1 ? (
            <div className="actions">
              <button aria-label="이전" disabled={!p} onClick={() => setPage(p - 1)}>
                <ChevronLeft />
              </button>
              {p + 1} / {pages}
              <button aria-label="다음" disabled={p >= pages - 1} onClick={() => setPage(p + 1)}>
                <ChevronRight />
              </button>
            </div>
          ) : (
            !history && (
              <a href="#/history">
                실행 기록 보기 <ChevronRight size={14} />
              </a>
            )
          )}
        </div>
      </section>
    </>
  )
}
