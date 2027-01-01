import { useState, useEffect } from 'react'
import { ArrowLeft, FlaskConical, LoaderCircle, Save, Square } from 'lucide-react'
import { api, type Detail, kindName, label, type Workflow } from './api'
import { has, workflowError } from './workflow'
import type { Draft, Evaluation, Trial, TrialInput } from './editor-api'
import { CopyText, Dialog, Notice, Pill, Wait } from './ui'
import { TrialSample, TrialImages } from './TrialSample'
import { RolloutResults } from './Rollouts'

const running = (t?: Trial | null) => t?.state === 'running' || t?.state === 'stopping'

export function useTrial(url: string) {
  const path = url + '/trials'
  const [current, set] = useState<Trial | null>()
  const [stamp, remember] = useState('')
  const [pending, request] = useState(false)
  const [error, report] = useState('')
  const busy = running(current)
  useEffect(() => {
    const abort = new AbortController()
    let timer: number
    const read = async (id: string) => {
      try {
        const next = await api<Trial | null>(path + id, undefined, abort.signal)
        if (abort.signal.aborted) return
        set(next)
        report('')
      } catch (e) {
        if (abort.signal.aborted) return
        report((e as Error).message)
        set(null)
      }
    }
    if (current === undefined) read('')
    else if (busy && current) timer = window.setTimeout(() => read('/' + current.id), 900)
    return () => {
      clearTimeout(timer)
      abort.abort()
    }
  }, [current, busy, path])
  const start = async (draft: Draft, options: TrialInput) => {
    if (pending || busy) return false
    request(true)
    report('')
    try {
      const next = await api<Trial>(path, { draft, ...options })
      remember(JSON.stringify(draft))
      set(next)
      return true
    } catch (e) {
      report((e as Error).message)
      return false
    } finally {
      request(false)
    }
  }
  const stop = async () => {
    if (!busy || !current || pending) return
    request(true)
    try {
      set(await api<Trial>(path + '/' + current.id + '/stop', {}))
    } catch (e) {
      report((e as Error).message)
    } finally {
      request(false)
    }
  }
  return { current, stamp, busy, pending, start, stop, error }
}

const criteria: Record<string, string> = {
  visual: '시각 근거',
  logic: '논리',
  coverage: '요구 충족',
  standalone: '독립성',
}

function Candidate({
  title,
  entry,
  after = false,
}: {
  title: string
  entry: Evaluation | null
  after?: boolean
}) {
  return (
    <article className={'candidate' + (after ? ' updated' : '')}>
      <div className="between">
        <h3>{title}</h3>
        {entry && <Pill state={entry.status} />}
      </div>
      {entry ? (
        <>
          <small>
            {after ? '초안' : entry.version} · {entry.model}
            {entry.profile && ' · ' + entry.profile} · {Array.from(entry.text).length}자
          </small>
          {entry.error && <Notice error>{entry.error}</Notice>}
          <p className="trial-text">{entry.text || '생성된 문장이 없습니다.'}</p>
          <div className="between">
            <b>검수 내역{entry.attempts.length > 1 && ' · ' + entry.attempts.length + '회 시도'}</b>
            {entry.text && <CopyText text={entry.text} />}
          </div>
          {entry.attempts.map((a) => {
            const checks = a.condition_review?.checks || []
            const matched = checks.filter(
              (c) => c.covered && c.visible && c.position_matches,
            ).length
            return (
              <div key={a.attempt} className="trial-checks">
                {a.steps?.length && (
                  <small className="trial-path">{a.steps.map(label).join(' → ')}</small>
                )}
                {a.rejection && (
                  <strong>
                    {a.attempt}차 · {a.rejected_by && label(a.rejected_by) + ' · '}
                    {label(a.rejection)}
                  </strong>
                )}
                {a.review &&
                  Object.entries(a.review)
                    .filter(([, ok]) => ok != null)
                    .map(([k, ok]) => (
                      <span key={k} className={ok ? 'pass' : 'fail'}>
                        {criteria[k] || k} {ok ? '✓' : '×'}
                      </span>
                    ))}
                {!!checks.length && (
                  <span className={matched === checks.length ? 'pass' : 'fail'}>
                    조건 일치 {matched}/{checks.length}
                  </span>
                )}
              </div>
            )
          })}
          <RolloutResults result={entry} />
        </>
      ) : (
        <p className="muted">
          기존 결과가 없습니다. 샘플 선택에서 기준 버전 추가 생성을 선택하면 함께 비교할 수
          있습니다.
        </p>
      )}
    </article>
  )
}

function rerunInput(t: Trial, draft: Draft): TrialInput {
  return {
    run: t.run,
    job_id: t.job_id,
    sample_id: t.sample_id,
    profile: draft.settings.pipeline.profiles.some((p) => p.name === t.profile) ? t.profile : null,
    baseline: false,
    reuse: t.result?.source === 'generated' && t.version === draft.version ? t.id : undefined,
  }
}

function TrialProgress({
  trial: t,
  pending,
  stop,
}: {
  trial: Trial
  pending: boolean
  stop: () => void
}) {
  return (
    <div className="trial-running">
      <LoaderCircle size={30} className="spin" />
      <h3>
        {t.sample_id} · {t.stage.startsWith('baseline:') ? '기준 버전' : '초안'} ·{' '}
        {label(t.stage.replace('baseline:', ''))}
      </h3>
      <p>
        {t.state === 'stopping'
          ? '요청 중인 모델 응답을 기다리고 있습니다.'
          : (t.attempt ? t.attempt + '회차 · ' : '') + '창을 닫아도 테스트가 계속됩니다.'}
      </p>
      <button className="stop" disabled={pending || t.state === 'stopping'} onClick={stop}>
        <Square size={14} />
        테스트 중지
      </button>
    </div>
  )
}

function Comparison({
  trial: t,
  url,
  demo,
  stale,
  stamp,
}: {
  trial: Trial
  url: string
  demo: boolean
  stale: boolean
  stamp: string
}) {
  const r = t.result
  if (!r) return null
  return (
    <>
      {stale && (
        <Notice>
          {stamp ? '테스트 후 초안이 변경되었습니다.' : '서버에 남아 있는 최근 테스트입니다.'} 현재
          초안을 확인하려면 다시 테스트하세요.
        </Notice>
      )}
      <div className="compare-sample">
        <TrialImages url={url} run={t.run} id={r.job_id} images={r.images} />
        <div>
          <h3>
            {r.sample_id} · {kindName(r.kind)}
          </h3>
          <small>
            {t.run || 'train.jsonl'} · {r.images.length}장 · 편집 기준 {t.version}
          </small>
          {r.question && <p>{r.question}</p>}
        </div>
      </div>
      <div className="comparison">
        <Candidate
          title={r.source === 'generated' ? '기준 버전 생성' : '기존 결과'}
          entry={r.before}
        />
        <Candidate title="수정 결과" entry={r.after} after />
      </div>
      {r.before?.text && r.after.text === r.before.text && (
        <small>두 결과의 문장이 같습니다.{demo && ' 데모 서버는 저장된 응답을 재생합니다.'}</small>
      )}
    </>
  )
}

export function TrialDialog({
  url,
  dataset,
  draft,
  original,
  node,
  trial,
  demo,
  close,
  save,
}: {
  url: string
  dataset: Detail
  draft: Draft
  original: Workflow
  node: string
  trial: ReturnType<typeof useTrial>
  demo: boolean
  close: () => void
  save: () => void
}) {
  const { current: t, stamp, busy, pending, start, stop, error } = trial
  const [choose, setChoose] = useState(!stamp && !busy)
  const r = t?.result
  const graph = draft.settings.pipeline.workflow!
  const canRepeat =
    !workflowError(graph) && (!r || has(graph, r.kind === 'sft' ? 'solve' : 'caption'))
  const stale = stamp !== JSON.stringify(draft)
  const picker = !t || (!busy && choose)
  const submit = async (v: TrialInput) => {
    if (await start(draft, v)) setChoose(false)
  }

  const title = picker ? '샘플 테스트' : busy ? '테스트 진행 중' : '테스트 결과 비교'
  return (
    <Dialog className="trial-dialog" title={title} close={close}>
      {t === undefined ? (
        <Wait />
      ) : picker ? (
        <>
          {r && (
            <button className="link" onClick={() => setChoose(false)}>
              <ArrowLeft size={15} />
              최근 테스트 보기 · {r.sample_id}
            </button>
          )}
          <TrialSample {...{ dataset, url, node, draft, original, submit, pending, demo, error }} />
        </>
      ) : busy ? (
        <>
          {error && <Notice error>{error}</Notice>}
          <TrialProgress trial={t} pending={pending} stop={stop} />
        </>
      ) : (
        <>
          {error && <Notice error>{error}</Notice>}
          {t.error && <Notice error>{t.error}</Notice>}
          {t.state === 'stopped' && <Notice>테스트를 중지했습니다.</Notice>}
          <Comparison trial={t} url={url} demo={demo} stale={stale} stamp={stamp} />
          <div className="between trial-end">
            <button onClick={() => setChoose(true)}>
              <ArrowLeft size={15} />
              샘플 선택
            </button>
            <div className="actions">
              <button onClick={close}>편집으로 돌아가기</button>
              <button
                disabled={!canRepeat || pending || !!dataset.backend_issue}
                onClick={() => submit(rerunInput(t, draft))}
              >
                <FlaskConical size={15} />
                초안 다시 테스트
              </button>
              {r && !stale && (
                <button className="primary" onClick={save}>
                  <Save size={15} />새 버전 저장
                </button>
              )}
            </div>
          </div>
        </>
      )}
    </Dialog>
  )
}
