import { useEffect, useState } from 'react'
import { ArrowRight, ChevronLeft, ChevronRight, Play } from 'lucide-react'
import { enc, kindName, type Detail, useData, type Workflow } from './api'
import { has, path } from './workflow'
import type { Choice, Draft, TrialInput } from './editor-api'
import { Empty, Notice, Pill, SearchBox, Select, Wait } from './ui'
import { RolloutSummary } from './Rollouts'
import { forBranch, maxCalls } from './rollout'

function Thumbnail({ src, index }: { src: string; index: number }) {
  const [broken, fail] = useState(false)
  return broken ? (
    <small>이미지 {index + 1} 미리보기 불가</small>
  ) : (
    <a href={src} target="_blank" rel="noreferrer">
      <img alt={'입력 이미지 ' + (index + 1)} src={src} onError={() => fail(true)} />
    </a>
  )
}

export function TrialImages({
  url,
  run,
  id,
  images,
}: {
  url: string
  run: string | null
  id: number
  images: number | boolean[]
}) {
  const localImages = typeof images === 'number' ? Array<boolean>(images).fill(true) : images
  const path = url + '/choices/' + id + '/images/'
  const query = run ? '?run=' + enc(run) : ''
  return (
    <div className="images">
      {localImages.map((local, i) => {
        const src = path + i + query
        return local ? (
          <Thumbnail key={src} src={src} index={i} />
        ) : (
          <small key={i}>원격 이미지 {i + 1}</small>
        )
      })}
    </div>
  )
}

const limit = 8
export function TrialSample({
  dataset,
  url,
  node,
  draft,
  original,
  submit,
  pending,
  demo,
  error,
  pickOnly = false,
}: {
  dataset: Detail
  url: string
  node: string
  draft: Draft
  original: Workflow
  submit: (v: TrialInput, choice: Choice) => void
  pickOnly?: boolean
  pending: boolean
  demo: boolean
  error: string
}) {
  const runs = dataset.runs.filter((r) => r.total > 0)
  const [run, source] = useState(runs.find((r) => r.name === dataset.run?.name)?.name || '')
  const [config] = useState(() => dataset.config!.pipeline)
  const graph = draft.settings.pipeline.workflow!
  const solve = path(graph, 'solve')
  const caption = path(graph, 'caption')
  const all = !caption.length ? 'sft' : !solve.length ? 'caption' : ''
  const [kind, filter] = useState(
    solve.includes(node) ? 'sft' : caption.includes(node) ? 'caption' : all,
  )
  const [query, search] = useState('')
  const [q, setQ] = useState('')
  const [offset, page] = useState(0)
  const [id, pick] = useState(0)
  const [baseline, compare] = useState(false)
  const [profile, setProfile] = useState('')
  const profiles = draft.settings.pipeline.profiles
  const params = new URLSearchParams({ kind, q, offset: String(offset), limit: String(limit) })
  if (run) params.set('run', run)
  else params.set('version', draft.version)
  const { data, error: readError } = useData<{
    items: Choice[]
    more: boolean
    captions?: string[]
  }>(url + '/choices?' + params.toString())
  const captions = data?.captions ?? config.captions
  const job = data?.items.find((j) => j.id === id) || data?.items[0]
  const branch = job?.kind === 'sft' ? 'solve' : 'caption'
  const { rollouts } = draft.settings.pipeline
  const ranges = forBranch(graph, branch, rollouts)
  const calls = maxCalls(path(graph, branch), ranges)
  const model =
    draft.settings.pipeline.node_models?.[job?.kind === 'sft' ? 'solve' : 'caption'] ||
    draft.settings.teacher
  useEffect(() => {
    const timer = setTimeout(() => setQ(query), 240)
    return () => clearTimeout(timer)
  }, [query])
  function selectJob(jobId: number) {
    pick(jobId)
    compare(false)
    setProfile('')
  }
  function reset(start = 0) {
    page(start)
    selectJob(0)
  }
  const existing = job?.stage === 'accepted'
  const comparable = has(original, job?.kind === 'sft' ? 'solve' : 'caption')
  return (
    <>
      <div className="trial-filter">
        <Select
          aria-label="비교할 실행"
          value={run}
          onChange={(e) => {
            source(e.target.value)
            reset()
          }}
        >
          {runs.map((r) => (
            <option key={r.name} value={r.name}>
              실행 · {r.name}
            </option>
          ))}
          <option value="">입력 파일 · train.jsonl</option>
        </Select>
        <Select
          aria-label="작업 유형"
          value={kind}
          onChange={(e) => {
            filter(e.target.value)
            reset()
          }}
        >
          {all === '' && <option value="">모든 유형</option>}
          {!!caption.length && <option value="caption">모든 캡션</option>}
          {[...(solve.length ? ['sft'] : []), ...(caption.length ? captions : [])].map((k) => (
            <option key={k} value={k}>
              {kindName(k)}
            </option>
          ))}
        </Select>
        <SearchBox
          placeholder="샘플 ID 검색"
          text={query}
          change={(v) => {
            search(v)
            reset()
          }}
        />
      </div>
      {readError || !data || query !== q ? (
        <Wait error={readError} />
      ) : (
        <div className="trial-pick">
          <div>
            <div className="trial-choices">
              {data.items.map((j, i) => (
                <button key={j.id} onClick={() => selectJob(j.id)} aria-pressed={j === job}>
                  <span>
                    <b>
                      {offset + i + 1}. {j.sample_id}
                    </b>
                    <small>
                      {kindName(j.kind)} · 이미지 {j.images}장{j.profile && ' · ' + j.profile}
                    </small>
                  </span>
                  {run && <Pill state={j.stage} />}
                </button>
              ))}
              {!job && (
                <Empty title="표시할 샘플이 없습니다">실행 또는 작업 유형을 변경해 보세요.</Empty>
              )}
            </div>
            {(offset > 0 || data.more) && (
              <div className="between trial-pages">
                <button className="small" disabled={!offset} onClick={() => reset(offset - limit)}>
                  <ChevronLeft size={14} />
                  이전
                </button>
                <small>
                  {offset + 1}–{offset + data.items.length}
                </small>
                <button
                  className="small"
                  disabled={!data.more}
                  onClick={() => reset(offset + limit)}
                >
                  다음
                  <ChevronRight size={14} />
                </button>
              </div>
            )}
          </div>
          {job && (
            <div className="trial-preview">
              <TrialImages url={url} run={run} id={job.id} images={job.images} />
              {job.question && <p>{job.question}</p>}
              {!!profiles.length && (
                <label>
                  초안 프로필
                  <Select value={profile} onChange={(e) => setProfile(e.target.value)}>
                    <option value="">샘플별 자동 선택</option>
                    {profiles.map((p, i) => (
                      <option value={p.name} key={i}>
                        {p.name}
                      </option>
                    ))}
                  </Select>
                </label>
              )}
              {pickOnly ? (
                <p className="muted">
                  선택한 샘플에서 노드별 입력과 기존 결과를 확인할 수 있습니다.
                </p>
              ) : existing ? (
                <p className="muted">이 실행에서 채택한 후보를 비교에 재사용합니다.</p>
              ) : !comparable ? (
                <p className="muted">기준 버전에 이 생성 경로가 없어 초안만 실행합니다.</p>
              ) : (
                <label className="trial-option">
                  <input
                    type="checkbox"
                    checked={baseline}
                    onChange={(e) => compare(e.target.checked)}
                  />
                  <span>
                    기존 문장이 없으면 {draft.version} 버전도 생성해 비교
                    <small>기준 버전의 생성 및 검수 비용이 추가됩니다.</small>
                  </span>
                </label>
              )}
            </div>
          )}
        </div>
      )}
      {dataset.backend_issue && <Notice error>{dataset.backend_issue}</Notice>}
      {error && <Notice error>{error}</Notice>}
      {!pickOnly && job && <RolloutSummary ranges={ranges} />}
      <div className="between trial-start">
        <small>
          {pickOnly
            ? '샘플을 선택하는 동안에는 모델을 호출하지 않습니다.'
            : demo
              ? '데모는 저장된 응답을 재생하므로 문장이 같을 수 있습니다.'
              : model.model +
                ' · 초안 모델 호출 최대 ' +
                calls +
                '회 · 다듬기와 검수를 포함한 모델 호출 비용이 발생할 수 있습니다.'}
          <br />
          테스트는 실행 기록과 학습 파일에 저장되지 않습니다.
          {draft.settings.pipeline.curation && (
            <>
              <br />
              배치 정제는 샘플 테스트와 노드 디버깅에 적용되지 않습니다.
            </>
          )}
        </small>
        <button
          className="primary"
          disabled={
            !job || !!readError || (!pickOnly && !!dataset.backend_issue) || pending || query !== q
          }
          onClick={() =>
            job &&
            submit(
              {
                run: run || null,
                job_id: job.id,
                sample_id: job.sample_id,
                profile: profile || null,
                baseline: comparable && !existing && baseline,
              },
              job,
            )
          }
        >
          {pickOnly ? <ArrowRight size={15} /> : <Play size={15} />}
          {pending ? '요청 중…' : pickOnly ? '이 샘플 선택' : '1건 테스트 실행'}
        </button>
      </div>
    </>
  )
}
