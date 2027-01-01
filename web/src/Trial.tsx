import { useState, useEffect } from 'react'
import { ArrowLeft, FlaskConical, LoaderCircle, Save, Square } from 'lucide-react'
import { api, type Detail, kindName, label } from './api'
import { type Draft, type Evaluation, type Trial, type TrialInput } from './editor-api'
import { CopyText, Dialog, Notice, Pill, Wait } from './ui'
import { TrialSample, imagePath, Thumbnail } from './TrialSample'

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
    else if (busy) timer = window.setTimeout(() => read('/' + current!.id), 900)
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
            <b>검수 · {entry.attempts.length}회 시도</b>
            {entry.text && <CopyText text={entry.text} />}
          </div>
          {entry.attempts.map((a) => {
            const checks = a.condition_review?.checks || []
            const matched = checks.filter(
              (c) => c.covered && c.visible && c.position_matches,
            ).length
            return (
              <div key={a.attempt} className="trial-checks">
                {a.rejection && (
                  <strong>
                    {a.attempt}차 · {label(a.rejection)}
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

export function TrialDialog({
  url,
  dataset,
  draft,
  node,
  trial,
  demo,
  close,
  save,
}: {
  url: string
  dataset: Detail
  draft: Draft
  node: string
  trial: ReturnType<typeof useTrial>
  demo: boolean
  close: () => void
  save: () => void
}) {
  const { current: t, stamp, busy, pending, start, stop, error } = trial
  const [choose, setChoose] = useState(!stamp && !busy)
  const r = t?.result
  const stale = stamp !== JSON.stringify(draft)
  const picker = !busy && (!t || choose)
  const submit = async (v: TrialInput) => {
    if (await start(draft, v)) {
      setChoose(false)
    }
  }
  return (
    <Dialog
      className="trial-dialog"
      title={picker ? '샘플 테스트' : busy ? '테스트 진행 중' : '테스트 결과 비교'}
      close={close}
    >
      {t === undefined ? (
        <Wait />
      ) : picker ? (
        <>
          {r && (
            <button
              className="link"
              onClick={() => {
                setChoose(false)
              }}
            >
              <ArrowLeft size={15} />
              최근 테스트 보기 · {r.sample_id}
            </button>
          )}
          <TrialSample {...{ dataset, url, node, draft, submit, pending, demo, error }} />
        </>
      ) : (
        t && (
          <>
            {error && <Notice error>{error}</Notice>}
            {busy ? (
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
                <button
                  className="stop"
                  disabled={pending || t.state === 'stopping'}
                  onClick={stop}
                >
                  <Square size={14} />
                  테스트 중지
                </button>
              </div>
            ) : (
              <>
                {t.error && <Notice error>{t.error}</Notice>}
                {t.state === 'stopped' && <Notice>테스트를 중지했습니다.</Notice>}
                {r && (
                  <>
                    {stale && (
                      <Notice>
                        {stamp
                          ? '테스트 후 초안이 변경되었습니다.'
                          : '서버에 남아 있는 최근 테스트입니다.'}{' '}
                        현재 초안을 확인하려면 다시 테스트하세요.
                      </Notice>
                    )}
                    <div className="compare-sample">
                      <div className="images">
                        {r.images.map((local, i) => {
                          const src = imagePath(url, t.run, r.job_id, i)
                          return local ? (
                            <Thumbnail key={src} src={src} index={i} />
                          ) : (
                            <small key={i}>원격 이미지 {i + 1}</small>
                          )
                        })}
                      </div>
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
                      <small>
                        두 결과의 문장이 같습니다.{demo && ' 데모 서버는 저장된 응답을 재생합니다.'}
                      </small>
                    )}
                  </>
                )}
                <div className="between trial-end">
                  <button onClick={() => setChoose(true)}>
                    <ArrowLeft size={15} />
                    샘플 선택
                  </button>
                  <div className="actions">
                    <button onClick={close}>편집으로 돌아가기</button>
                    <button
                      disabled={pending || !!dataset.backend_issue}
                      onClick={() =>
                        submit({
                          run: t.run,
                          job_id: t.job_id,
                          sample_id: t.sample_id,
                          profile: draft.settings.pipeline.profiles.some(
                            (p) => p.name === t.profile,
                          )
                            ? t.profile
                            : null,
                          baseline: false,
                          reuse:
                            r?.source === 'generated' && t.version === draft.version
                              ? t.id
                              : undefined,
                        })
                      }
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
          </>
        )
      )}
    </Dialog>
  )
}
