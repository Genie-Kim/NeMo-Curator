import { useState } from 'react'
import { GitBranch, History, RotateCcw, Check } from 'lucide-react'
import { api, date, enc, useData } from './api'
import { type Draft, type Recipe } from './editor-api'
import { Dialog, Notice, Wait } from './ui'
import { WorkflowSummary } from './WorkflowSummary'
import { RolloutSummary } from './Rollouts'

type Shared = { url: string; close: () => void }
export function SaveVersion({
  url,
  draft,
  close,
  saved,
}: Shared & { draft: Draft; saved: (v: Recipe) => void }) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  return (
    <Dialog
      title="새 버전 저장"
      close={() => {
        if (!busy) close()
      }}
    >
      <form
        onSubmit={async (e) => {
          e.preventDefault()
          if (busy) return
          setBusy(true)
          const form = new FormData(e.currentTarget)
          try {
            saved(
              await api<Recipe>(url + '/versions', {
                draft,
                name: form.get('name'),
                note: form.get('note'),
              }),
            )
          } catch (e) {
            setError((e as Error).message)
            setBusy(false)
          }
        }}
      >
        <p>
          <b>{draft.version}</b>에서 편집한 노드 {draft.settings.pipeline.workflow?.nodes.length}
          개와 연결 순서, 배치, 프롬프트, 모델 설정을 이 데이터셋의 새 버전으로 저장합니다. 활성
          버전은 유지됩니다.
        </p>
        <WorkflowSummary
          graph={draft.settings.pipeline.workflow}
          reference={'judge_conditions' in draft.templates}
        />
        <RolloutSummary ranges={draft.settings.pipeline.rollouts} />
        <label>
          버전 이름
          <input
            required
            autoFocus
            name="name"
            placeholder="예시 · math-v2"
            maxLength={80}
            pattern="[\p{L}\p{N}_\-][\p{L}\p{N}_.\-]*"
            title="공백 없이 한글, 영문, 숫자, 하이픈, 점, 밑줄을 사용하세요. 첫 글자에는 점을 사용할 수 없습니다."
          />
        </label>
        <label>
          변경 메모
          <input
            name="note"
            maxLength={500}
            placeholder="변경한 내용과 테스트 결과를 남겨 두세요"
          />
        </label>
        {error && <Notice error>{error}</Notice>}
        <footer>
          <button type="button" onClick={close} disabled={busy}>
            취소
          </button>
          <button className="primary" disabled={busy}>
            {busy ? '저장 중…' : '저장'}
          </button>
        </footer>
      </form>
    </Dialog>
  )
}

export function Versions({
  url,
  base,
  close,
  loaded,
  discard,
  message,
}: Shared & {
  base?: Recipe
  loaded: (v: Recipe, action: 'load' | 'activate') => void
  discard: () => boolean
  message: string
}) {
  const [target, setTarget] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [revision, refresh] = useState(0)
  const { data, error: readError } = useData<Recipe>(
    url + '/recipe?version=' + enc(base?.version || 'base'),
    0,
    revision,
  )
  const items = (data?.versions || [])
    .slice()
    .sort((a, b) => (b.created_at || 0) - (a.created_at || 0))
  const active = data?.active
  const rollback = (name: string) =>
    name === 'base' ||
    (active !== 'base' &&
      items.findIndex((i) => i.name === name) > items.findIndex((i) => i.name === active))
  const change = async (name: string, action: 'load' | 'activate') => {
    if (busy || !discard()) return
    setBusy(true)
    setError('')
    try {
      const recipe =
        action === 'activate'
          ? await api<Recipe>(url + '/activate', { name, expected_active: active })
          : await api<Recipe>(url + '/recipe?version=' + enc(name))
      loaded(recipe, action)
    } catch (e) {
      setError((e as Error).message)
      setBusy(false)
      setTarget('')
      refresh((n) => n + 1)
    }
  }
  return (
    <Dialog
      className="version-list"
      title="버전 관리"
      close={() => {
        if (!busy) close()
      }}
    >
      {error && <Notice error>{error}</Notice>}
      {readError || !data ? (
        <Wait error={readError} />
      ) : target ? (
        <>
          <h3>
            <History size={17} />
            {rollback(target) ? '이 버전으로 롤백할까요?' : '이 버전을 활성화할까요?'}
          </h3>
          <div className="version-transition">
            <span>{active}</span>→<b>{target}</b>
          </div>
          <p>
            이 데이터셋의 다음 실행부터 기본값으로 사용합니다. 진행 중인 실행과 기존 결과는 그대로
            유지됩니다.
          </p>
          <div className="actions end">
            <button disabled={busy} onClick={() => setTarget('')}>
              취소
            </button>
            <button className="primary" disabled={busy} onClick={() => change(target, 'activate')}>
              {rollback(target) ? '롤백 확인' : '활성화 확인'}
            </button>
          </div>
        </>
      ) : (
        <>
          {message && (
            <p className="edit-message" role="status">
              {message}
            </p>
          )}
          <p>
            {base
              ? '불러오면 해당 버전을 기준으로 편집합니다. 활성화하면 새 실행의 기본값도 변경됩니다.'
              : '현재 버전을 읽을 수 없습니다. 확인된 이전 버전이나 base를 선택해 복구하세요.'}
          </p>
          <div className="version-rows">
            {items.map((v) => (
              <article key={v.name} className={active === v.name ? 'is-active' : ''}>
                <div>
                  <h3>
                    {v.name}
                    {active === v.name && (
                      <em>
                        <Check size={13} />
                        활성
                      </em>
                    )}
                    {base?.version === v.name && <small>편집 기준</small>}
                  </h3>
                  <small>
                    {
                      {
                        base: '기본 파일',
                        manual: '직접 저장',
                        optimizer: 'Optimizer',
                        rsi: 'AI 최적화',
                      }[v.source]
                    }
                    {v.created_at && ' · ' + date(v.created_at)}
                    {v.node_count && ' · 노드 ' + v.node_count + '개'}
                    {v.parent && (
                      <>
                        {' '}
                        · <GitBranch size={13} />
                        {v.parent}
                      </>
                    )}
                  </small>
                  {v.note && <p>{v.note}</p>}
                </div>
                <div className="actions">
                  {base && (
                    <button
                      disabled={busy}
                      className="small"
                      onClick={() => change(v.name, 'load')}
                    >
                      불러오기
                    </button>
                  )}
                  {active !== v.name && (
                    <button className="small" disabled={busy} onClick={() => setTarget(v.name)}>
                      {rollback(v.name) ? (
                        <>
                          <RotateCcw size={13} />
                          롤백
                        </>
                      ) : (
                        '활성화'
                      )}
                    </button>
                  )}
                </div>
              </article>
            ))}
          </div>
        </>
      )}
    </Dialog>
  )
}
