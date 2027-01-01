import { useState, lazy, Suspense } from 'react'
import { Clock3, Workflow, Table2, Square, Play, Plus, History } from 'lucide-react'
import {
  busy,
  date,
  type Detail,
  type Run,
  datasetUrl,
  runUrl,
  pageUrl,
  enc,
  kindName,
  num,
  useData,
} from './api'
import { type Action } from './Controls'
import { Flow } from './Flow'
import { Samples, Timeline, SampleDetail } from './Results'
import { Wait, Notice, Pill, Progress, Select, Empty, Launch } from './ui'
const PipelineEditor = lazy(() => import('./PipelineEditor'))
const tabs = [
  ['flow', '파이프라인', Workflow],
  ['samples', '샘플 및 결과', Table2],
  ['events', '타임라인', Clock3],
] as const

function Stats({ run: r, dataset }: { run: Run; dataset: string }) {
  return (
    <div className="stats panel">
      <div>
        <span>{r.total > r.rows ? '작업' : '샘플'} 진행률</span>
        <Progress run={r} />
      </div>
      {(
        [
          ['active', '처리 중'],
          ['pending', '대기'],
          ['accepted', '채택'],
          ['rejected', '반려'],
          ['failed', '실패'],
        ] as const
      ).map(([k, v]) => (
        <a title={v + ' 작업 보기'} href={pageUrl(dataset, r.name, 'samples') + '/' + k} key={k}>
          <span>
            <i className={'dot ' + k} />
            {v}
          </span>
          <b>{num(r.counts[k])}</b>
        </a>
      ))}
    </div>
  )
}
export function Workspace({
  id,
  runName,
  tab,
  action,
  revision,
  refresh,
  demo,
  filter,
}: {
  filter: string
  id: string
  runName: string
  tab: string
  action?: (a: Action) => void
  revision: number
  refresh: () => void
  demo: boolean
}) {
  const { data: ds, error } = useData<Detail>(
    datasetUrl(id) + (runName ? '?run=' + enc(runName) : ''),
    2200,
    revision,
  )
  const [job, setJob] = useState(0)
  const [editing, edit] = useState<string | null>(null)
  if (!ds) return <Wait error={error} />
  const r = ds.run,
    cfg = r?.config || ds.config,
    templates = r?.templates || ds.templates
  const current = ds.runs.find(busy)
  const canResume = r && !current && !!(r.counts.pending + r.counts.failed)
  const url = r ? runUrl(ds.name, r.name) : ''
  const period = busy(r) ? 1500 : 0
  const controls = action && ds.kind !== 'mixed' && (
    <div className="actions">
      {!!ds.runs.length && (
        <Select
          icon={History}
          value={r?.name}
          aria-label="실행 선택"
          onChange={(e) => {
            location.hash = pageUrl(ds.name, e.target.value, tab)
          }}
        >
          {ds.runs.map((a) => (
            <option key={a.name} value={a.name}>
              {a.name}
              {busy(a) ? ' · 진행 중' : ''}
            </option>
          ))}
        </Select>
      )}
      {current ? (
        current.name !== r?.name ? (
          <a className="button" href={pageUrl(id, current.name)}>
            진행 중인 실행
          </a>
        ) : current.owned ? (
          <button
            className="stop"
            disabled={current.state === 'stopping'}
            onClick={() => action({ type: 'stop', dataset: id, run: current })}
          >
            <Square size={14} fill="currentColor" />
            {current.state === 'stopping' ? '중지 요청됨' : '생성 중지'}
          </button>
        ) : (
          <span>외부 실행</span>
        )
      ) : canResume ? (
        <>
          <button onClick={() => action({ type: 'start', dataset: id })} disabled={!ds.config}>
            <Plus size={16} />새 실행
          </button>
          <button
            className="primary"
            onClick={() => action({ type: 'resume', dataset: id, run: r })}
            disabled={!ds.config}
          >
            <Play size={15} fill="currentColor" />
            생성 재개
          </button>
        </>
      ) : (
        <Launch disabled={!ds.config} onClick={() => action({ type: 'start', dataset: id })} />
      )}
    </div>
  )
  const props = r && { url, run: r, period, revision, open: setJob }
  return (
    <>
      <div className="heading detail">
        <div>
          <div className="actions">
            <h1>{ds.name}</h1>
            <Pill state={r?.state || 'idle'} />
          </div>
          <div className="metadata">
            <span>{kindName(ds.kind)}</span>
            {(r?.version || ds.active) && (
              <>
                <i />
                <span>프롬프트 {r?.version || ds.active}</span>
              </>
            )}
            {(r || ds.config) && (
              <>
                <i />
                <span>워커 {r?.workers || ds.config?.pipeline.workers || 0}개</span>
              </>
            )}
            {!!r?.rows && (
              <>
                <i />
                <span>입력 {num(r.rows)}개</span>
              </>
            )}
            {r?.started_at && (
              <>
                <i />
                <span>{date(r.started_at)} 시작</span>
              </>
            )}
          </div>
        </div>
        {controls ||
          (!!ds.runs.length && (
            <Select
              value={r?.name}
              aria-label="실행 선택"
              onChange={(e) => {
                location.hash = pageUrl(ds.name, e.target.value, tab)
              }}
            >
              {ds.runs.map((a) => (
                <option key={a.name}>{a.name}</option>
              ))}
            </Select>
          ))}
      </div>
      {(error || ds.error || r?.error) && <Notice error>{error || ds.error || r?.error}</Notice>}
      {ds.kind === 'mixed' && (
        <Notice>
          이전 혼합 데이터셋은 조회 전용입니다. 새로 생성할 때는 SFT와 캡션을 별도 데이터셋으로
          만드세요.
        </Notice>
      )}
      {ds.error && action && !ds.config && ds.kind !== 'mixed' && (
        <button onClick={() => edit('recover')}>
          <History size={16} />
          이전 버전으로 복구
        </button>
      )}
      {action && !current && ds.backend_issue && <Notice>{ds.backend_issue}</Notice>}
      {!!ds.unavailable?.length && (
        <Notice error>읽을 수 없는 실행 · {ds.unavailable.join(', ')}</Notice>
      )}
      {r?.phase === 'exporting' && r.state === 'running' && (
        <Notice>검수 내역과 학습 파일을 저장하고 있습니다.</Notice>
      )}
      {r?.state === 'stopping' && (
        <Notice>진행 중인 요청이 끝나면 체크포인트를 저장하고 중지합니다.</Notice>
      )}
      {r && busy(r) && !r.total && (
        <Notice>입력 파일과 이미지, 데이터 분할을 확인하고 있습니다.</Notice>
      )}
      {r && r.total > 0 && <Stats run={r} dataset={id} />}
      <nav className="tabs">
        {tabs.map(([k, title, Icon]) => (
          <a key={k} href={pageUrl(ds.name, r?.name, k)} className={tab === k ? 'selected' : ''}>
            <Icon size={17} />
            {title}
          </a>
        ))}
      </nav>
      {tab === 'flow' && cfg && templates ? (
        <Flow
          key={(r?.name || '') + (r?.hash || '')}
          config={cfg}
          templates={templates}
          run={r}
          edit={action && ds.config ? edit : undefined}
        />
      ) : !props || !r?.total ? (
        <section className="panel">
          <Empty
            title={
              ds.kind === 'mixed'
                ? '저장된 실행 기록이 없습니다'
                : !cfg
                  ? '설정을 확인하세요'
                  : r
                    ? '아직 처리할 작업이 없습니다'
                    : '아직 실행 기록이 없습니다'
            }
          >
            {!r && cfg && '생성을 시작하면 진행 상황과 결과가 여기에 표시됩니다.'}
          </Empty>
        </section>
      ) : tab === 'events' ? (
        <Timeline {...props} />
      ) : (
        <Samples {...props} initial={filter} />
      )}
      {!!job && r && <SampleDetail id={job} url={url} period={period} close={() => setJob(0)} />}
      {editing !== null && (
        <Suspense fallback={<Wait />}>
          <PipelineEditor
            dataset={ds}
            initial={editing}
            demo={demo}
            refresh={refresh}
            close={() => edit(null)}
          />
        </Suspense>
      )}
    </>
  )
}
