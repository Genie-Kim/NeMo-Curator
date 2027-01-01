import { Throughput } from './Throughput'
import { CallDetails, UsageSummary } from './Usage'
import { useEffect, useState } from 'react'
import {
  Check,
  ChevronLeft,
  ChevronRight,
  Download,
  FileText,
  Clock3,
  X,
  ImageOff,
} from 'lucide-react'
import {
  useData,
  type Run,
  type Job,
  type JobDetail,
  type Events,
  type Attempt,
  label,
  num,
  date,
  kindName,
  enc,
} from './api'
import { Dialog, Pill, CopyText, Wait, Notice, Empty, SearchBox, Select } from './ui'
import { RolloutResults } from './Rollouts'

const curationMessage = {
  output_length: '채택된 생성문이 출력 글자 수 범위를 벗어나 학습 파일에서 제외되었습니다.',
  output_duplicate: '채택된 생성문이 출력 중복 기준에 따라 학습 파일에서 제외되었습니다.',
  pending: '채택된 생성문을 배치 정제한 뒤 학습 파일 포함 여부를 확인할 수 있습니다.',
}

type ViewProps = {
  url: string
  run: Run
  period: number
  revision: number
  open: (id: number) => void
}
function Pages({
  previous,
  next,
  children,
}: {
  previous?: () => void
  next?: () => void
  children: React.ReactNode
}) {
  return (
    <div className="pagination">
      <button className="bare" disabled={!previous} onClick={previous} aria-label="이전 페이지">
        <ChevronLeft />
      </button>
      {children}
      <button className="bare" disabled={!next} onClick={next} aria-label="다음 페이지">
        <ChevronRight />
      </button>
    </div>
  )
}
export function Samples({
  url,
  run,
  period,
  revision,
  open,
  initial,
}: ViewProps & { initial: string }) {
  const [filter, setFilter] = useState(initial),
    [kind, setKind] = useState(''),
    [query, setQuery] = useState(''),
    [term, setTerm] = useState(''),
    [page, setPage] = useState(0)
  const limit = 20
  useEffect(() => {
    const id = setTimeout(() => {
      setTerm(query)
      setPage(0)
    }, 250)
    return () => clearTimeout(id)
  }, [query])
  const { data, error } = useData<{ items: Job[]; total: number }>(
    `${url}/jobs?status=${filter}&kind=${kind}&q=${enc(term)}&limit=${limit}&offset=${page * limit}`,
    period,
    revision,
  )
  useEffect(() => {
    if (data && page > 0 && data.total <= page * limit)
      setPage(Math.max(0, Math.ceil(data.total / limit) - 1))
  }, [data, page])
  return (
    <section className="panel">
      <div className="tools between">
        <div className="actions">
          <SearchBox placeholder="샘플 ID 검색" text={query} change={setQuery} />
          <Select
            aria-label="작업 상태"
            value={filter}
            onChange={(e) => {
              setFilter(e.target.value)
              setPage(0)
            }}
          >
            <option value="">전체 상태 ({num(run.total)})</option>
            {(['active', 'pending', 'accepted', 'rejected', 'failed'] as const).map((s) => (
              <option key={s} value={s}>
                {label(s)} ({num(run.counts[s])})
              </option>
            ))}
          </Select>
          <Select
            aria-label="작업 유형"
            value={kind}
            onChange={(e) => {
              setKind(e.target.value)
              setPage(0)
            }}
          >
            <option value="">모든 유형</option>
            {Object.keys(run.jobs).map((k) => (
              <option key={k} value={k}>
                {kindName(k)}
              </option>
            ))}
          </Select>
        </div>
        <div className="actions">
          {run.curation && (
            <small className="muted">
              채택 {num(run.counts.accepted)}건 중 학습 데이터 {num(run.curation.exported)}건 저장
            </small>
          )}
          {run.exports.map((k) => (
            <a className="button small" download key={k} href={url + '/export/' + k}>
              <Download size={14} />
              {k}.jsonl
            </a>
          ))}
        </div>
      </div>
      {error || !data ? (
        <Wait error={error} />
      ) : !data.total ? (
        <Empty title="해당 조건의 작업이 없습니다" />
      ) : (
        <>
          <div className="overflow">
            <table className="samples">
              <thead>
                <tr>
                  <th>샘플 ID</th>
                  <th>유형</th>
                  <th>현재 단계</th>
                  <th>출력 프로필</th>
                  <th>생성 결과 미리보기</th>
                  <th>업데이트</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {data.items.map((job) => (
                  <tr key={job.id} onClick={() => open(job.id)}>
                    <td>
                      <button
                        className="link"
                        onClick={(e) => {
                          e.stopPropagation()
                          open(job.id)
                        }}
                      >
                        {job.sample_id}
                      </button>
                    </td>
                    <td>{kindName(job.kind)}</td>
                    <td>
                      <Pill state={job.stage} />
                    </td>
                    <td className="profile-name" title={job.profile}>
                      {job.profile || '—'}
                    </td>
                    <td className="preview">
                      <div>{job.preview || '—'}</div>
                      {job.rejection && <small className="red">{label(job.rejection)}</small>}
                    </td>
                    <td className="muted">{date(job.updated_at, true)}</td>
                    <td>
                      <ChevronRight size={16} />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="panel-foot between">
            <span>작업 {num(data.total)}건</span>
            <Pages
              previous={page ? () => setPage(page - 1) : undefined}
              next={page + 1 < Math.ceil(data.total / limit) ? () => setPage(page + 1) : undefined}
            >
              {page + 1} / {Math.ceil(data.total / limit)}
            </Pages>
          </div>
        </>
      )}
    </section>
  )
}
function operations(run: Run) {
  const pipeline = run.config?.pipeline
  const stages =
    pipeline?.workflow?.nodes.map((n) => (n.id.startsWith('check-') ? 'check' : n.id)) || []
  return [
    ...new Set([
      'started',
      'resumed',
      ...(pipeline?.rollouts?.length ? ['rollout', 'score_rollout'] : []),
      ...stages,
      ...(pipeline?.blind_retry
        ? stages.filter((id) => id === 'solve' || id === 'caption').map((id) => 'retry_' + id)
        : []),
      'accepted',
      'rejected',
      'failed',
      'pending',
      'completed',
      'stopped',
      'error',
    ]),
  ]
}
function EventList({ events, open }: { events: Events; open?: (id: number) => void }) {
  return (
    <div className="timeline">
      {events.items.map((item) => (
        <div key={item.id} className="event">
          <time title={new Date(item.ts * 1000).toLocaleString('ko')}>
            {date(item.ts, true)}
            <small>.{String(Math.floor(item.ts * 1000) % 1000).padStart(3, '0')}</small>
          </time>
          <span className={'tick ' + item.stage} />
          <div className="event-step">
            <b>{label(item.stage)}</b>
            {item.range_id && (
              <small title={item.range_id}>
                {Array.from(new Set(item.range_id.split('..')))
                  .map(label)
                  .join(' → ')}{' '}
                구간 · 후보 #{item.draw_index}
              </small>
            )}
            {item.calls && <CallDetails calls={item.calls} />}
          </div>
          {item.job_id && open ? (
            <button className="link" onClick={() => open(item.job_id!)}>
              {item.sample_id} <ChevronRight size={14} />
            </button>
          ) : (
            <span />
          )}
          <span className="muted">
            {item.kind && kindName(item.kind)}{' '}
            {!item.range_id &&
              (['rollout', 'score_rollout'].includes(item.stage)
                ? ' · 후보 #' + item.attempt
                : item.attempt > 1 && ' · ' + item.attempt + '차')}
          </span>
        </div>
      ))}
    </div>
  )
}
export function Timeline({ url, run, period, revision, open }: ViewProps) {
  const [cursor, set] = useState<number[]>([0]),
    [stage, setStage] = useState('')
  const before = cursor[cursor.length - 1]
  const { data, error } = useData<Events>(
    `${url}/events?limit=40&before=${before}&stage=${stage}`,
    before ? 0 : period,
    revision,
  )
  return (
    <section className="panel">
      {run.history && <Throughput url={url} period={period} revision={revision} />}
      <UsageSummary usage={run.usage} />
      <div className="tools between">
        <h2>
          <Clock3 />
          이벤트 기록
        </h2>
        <div className="actions">
          <Select
            aria-label="단계 필터"
            value={stage}
            onChange={(e) => {
              setStage(e.target.value)
              set([0])
            }}
          >
            <option value="">모든 단계</option>
            {operations(run).map((s) => (
              <option key={s} value={s}>
                {label(s)}
              </option>
            ))}
          </Select>
          {before > 0 && <button onClick={() => set([0])}>최신으로</button>}
        </div>
      </div>
      {error || !data ? (
        <Wait error={error} />
      ) : !data.items.length ? (
        <Empty
          title={
            run.history
              ? '기록된 이벤트가 없습니다'
              : '이 실행은 단계별 시각을 기록하기 전에 생성됐습니다'
          }
        />
      ) : (
        <>
          <div className="panel-foot between">
            <span>{date(data.items[0].ts)} 기준 · 최신순</span>
            <Pages
              previous={before ? () => set(cursor.slice(0, -1)) : undefined}
              next={data.next ? () => set([...cursor, data.next!]) : undefined}
            >
              {cursor.length}페이지
            </Pages>
          </div>
          <EventList events={data} open={open} />
        </>
      )}
    </section>
  )
}
type StepResult = Pick<Attempt, 'candidate' | 'review' | 'condition_review'>

function Review({ attempt: a }: { attempt: Attempt }) {
  return (
    <article className="review">
      <div className="between">
        <h3>
          {a.attempt}차 시도 {a.generation_mode && <small>· {a.generation_mode}</small>}
        </h3>
        {a.rejection && (
          <b className="red">
            {a.rejected_by && label(a.rejected_by) + ' · '}
            {label(a.rejection)}
          </b>
        )}
      </div>
      {a.nodes?.length ? (
        <>
          <small>{a.nodes.map((n) => label(n.id)).join(' → ')}</small>
          {a.nodes.map(
            (n) =>
              (n.candidate || n.review || n.condition_review) && (
                <details key={n.id} open={n.id === a.rejected_by}>
                  <summary>{label(n.id)}</summary>
                  <NodeResult result={n} />
                </details>
              ),
          )}
        </>
      ) : (
        <NodeResult result={a} />
      )}
    </article>
  )
}

function NodeResult({ result: a }: { result: StepResult }) {
  const v = a.review
  return (
    <>
      {a.candidate && (
        <p>
          {a.candidate.text || a.candidate.explanation}
          {a.candidate.answer && '\n' + a.candidate.answer}
        </p>
      )}
      {a.candidate?.evidence?.map((e, i) => (
        <div key={i}>
          이미지 {e.image_index} · {e.fact}
        </div>
      ))}
      {v && (
        <>
          <div className="checks">
            {(
              [
                ['시각 근거', v.visual],
                ['논리', v.logic],
                ['충족도', v.coverage],
                ['독립성', v.standalone],
                ['출처 비노출', v.source_mention == null ? null : !v.source_mention],
              ] as const
            ).map(
              ([name, ok]) =>
                ok != null && (
                  <span className={ok ? 'ok' : 'red'} key={name}>
                    {ok ? <Check size={15} /> : <X size={15} />}
                    {name}
                  </span>
                ),
            )}
          </div>
          {v.source_mention && <p className="red">출처 노출 문구 · {v.source_mention}</p>}
          <p>{v.reason}</p>
        </>
      )}
      {a.condition_review && (
        <>
          <h4>캡션 조건 검수</h4>
          {a.condition_review.checks.map((c, i) => (
            <div key={i}>
              <b>#{c.condition_id} </b>
              {c.quote}
              <small>
                이미지 확인 {c.visible ? '✓' : '×'} · 내용 포함 {c.covered ? '✓' : '×'} · 위치 일치{' '}
                {c.position_matches ? '✓' : '×'}
              </small>
            </div>
          ))}
          <p>{a.condition_review.reason}</p>
        </>
      )}
    </>
  )
}
function PreviewImage({ src, index }: { src: string; index: number }) {
  const [fail, setFail] = useState(false)
  return fail ? (
    <span>
      <ImageOff />
      이미지를 확인할 수 없습니다.
    </span>
  ) : (
    <a href={src} target="_blank" rel="noreferrer">
      <img src={src} onError={() => setFail(true)} alt={'입력 이미지 ' + (index + 1)} />
    </a>
  )
}
export function SampleDetail({
  url,
  id,
  period,
  close,
}: {
  url: string
  id: number
  period: number
  close: () => void
}) {
  const [tab, set] = useState(0)
  const { data: j, error } = useData<JobDetail>(url + '/jobs/' + id, period)
  const events = useData<Events>(tab === 2 ? url + '/events?job=' + id + '&limit=100' : '', period)
  const output = j?.training?.text || j?.training?.messages?.[1].content
  const prompt = j?.training?.messages?.[0].content.find((b) => b.text)?.text || j?.question
  return (
    <Dialog side title={j?.sample_id || '작업 상세'} close={close}>
      {!j || error ? (
        <Wait error={error} />
      ) : (
        <>
          <div className="actions">
            <Pill state={j.stage} />
            <b>{kindName(j.kind)}</b>
            <span className="muted">
              {j.profile}
              {!!j.rollout_ranges?.length && ' 롤아웃 ' + j.rollout_ranges.length + '구간'}
              {j.attempts.length > 1 && ' ' + j.attempts.length + '회 시도'}
            </span>
          </div>
          <div className="images">
            {j.images.map((local, i) =>
              local ? (
                <PreviewImage key={i} src={url + '/jobs/' + id + '/images/' + i} index={i} />
              ) : (
                <span key={i}>원격 이미지 {i + 1} · 미리보기 제한</span>
              ),
            )}
          </div>
          {prompt && <div className="question">{prompt}</div>}
          <div className="switch">
            {['생성 결과', '검수 내역', '타임라인'].map((name, i) => (
              <button key={i} className={tab === i ? 'selected' : ''} onClick={() => set(i)}>
                {name}
              </button>
            ))}
          </div>
          {j.error && <Notice error>{j.error}</Notice>}
          {tab === 0 ? (
            <div>
              {output ? (
                <>
                  <div className="between">
                    <h3>
                      <FileText size={16} />
                      학습용 텍스트
                    </h3>
                    <CopyText text={output} />
                  </div>
                  <p className="generated">{output}</p>
                </>
              ) : (
                <>
                  <Notice>
                    {j.curation_reason
                      ? curationMessage[j.curation_reason]
                      : '학습 파일에 포함된 결과가 없습니다.'}
                  </Notice>
                  {j.attempts.length > 0 && <Review attempt={j.attempts[j.attempts.length - 1]} />}
                </>
              )}
              <RolloutResults result={j} />
            </div>
          ) : tab === 1 ? (
            j.attempts.length ? (
              j.attempts.map((a) => <Review key={a.attempt} attempt={a} />)
            ) : (
              <Empty title="아직 검수한 후보가 없습니다" />
            )
          ) : events.data ? (
            events.data.items.length ? (
              <EventList events={events.data} />
            ) : (
              <Empty title="기록된 이벤트가 없습니다" />
            )
          ) : (
            <Wait error={events.error} />
          )}
        </>
      )}
    </Dialog>
  )
}
