import {
  ArrowLeft,
  ArrowRightFromLine,
  ArrowRightToLine,
  Boxes,
  Box,
  Bug,
  PencilLine,
  Pin,
  PinOff,
  Play,
  Square,
  LoaderCircle,
} from 'lucide-react'
import { kindName, label, type Detail } from './api'
import type { Draft } from './editor-api'
import { Dialog, Notice, Select, Wait } from './ui'
import { TrialImages, TrialSample } from './TrialSample'
import type { DebugSession, Mode } from './debug-api'
import { DebugResults } from './DebugResults'
import { maxCalls, segment } from './rollout'
import { repairDetails } from './workflow'
import './debug.css'

const modes = [
  { id: 'node', title: '이 노드만', name: 'Run Node', icon: Box },
  { id: 'from', title: '여기서부터', name: 'Run From Node', icon: ArrowRightFromLine },
  { id: 'to', title: '여기까지', name: 'Run To Node', icon: ArrowRightToLine },
  { id: 'all', title: '전체 경로', name: 'Run All', icon: Boxes },
] as const

function range(mode: Mode, nodes: string[], id: string) {
  const i = nodes.indexOf(id)
  if (mode === 'from') return nodes.slice(i)
  if (mode === 'to') return nodes.slice(0, i + 1)
  if (mode === 'node') return [id]
  return nodes
}

type Props = {
  session: DebugSession
  url: string
  dataset: Detail
  draft: Draft
  demo: boolean
  close: () => void
  edit: (id: string) => void
}

export function DebugDialog({ session: d, url, dataset, draft, demo, close, edit }: Props) {
  const { mode, pinned, info, status, sample, busy } = d
  const locked = busy || pinned
  if (d.picking || !sample) {
    return (
      <Dialog
        title={
          <>
            <Bug size={19} />
            노드 디버깅 · 샘플 선택
          </>
        }
        className="debug-dialog"
        close={close}
      >
        {sample && (
          <button className="link" onClick={() => d.choose(false)}>
            <ArrowLeft size={15} />
            {sample.sample_id}로 돌아가기
          </button>
        )}
        <TrialSample
          dataset={dataset}
          draft={draft}
          url={url}
          demo={demo}
          node={d.node}
          original={draft.settings.pipeline.workflow!}
          pickOnly
          submit={d.selectSample}
          pending={false}
          error=""
        />
      </Dialog>
    )
  }
  const isolated = mode === 'node' || mode === 'from'
  const blocked = isolated && !info?.ready
  const chain = info ? range(mode, info.nodes, info.node) : []
  const { rollouts = [] } = draft.settings.pipeline
  const ranges = rollouts.filter((r) => info && segment(info.nodes, r).length)
  const calls = maxCalls(chain, mode === 'all' ? ranges : [])
  const local = info?.node.startsWith('check-')
  const backendError = calls ? dataset.backend_issue : null
  const changeSample = (
    <button className="small" onClick={() => d.choose(true)} disabled={locked}>
      샘플 변경
    </button>
  )
  const pinButton = (
    <button
      className="debug-pin"
      aria-pressed={pinned}
      disabled={busy || (!pinned && !info?.ready && !info?.input)}
      onClick={() => (pinned ? d.unpin() : d.submit('pin'))}
    >
      {pinned ? <PinOff size={15} /> : <Pin size={15} />}
      {pinned ? '고정 해제' : '입력 고정'}
    </button>
  )
  const footer = d.running ? (
    <div className="actions">
      <button
        disabled={d.requesting || status?.state === 'stopping'}
        className="stop"
        onClick={() => d.submit('stop')}
      >
        <Square size={15} />
        중지
      </button>
    </div>
  ) : info ? (
    <>
      <small>
        {demo
          ? '데모에서는 저장한 응답을 재생합니다.'
          : calls
            ? '모델 호출 비용이 발생할 수 있습니다.'
            : '이 단계는 모델을 호출하지 않습니다.'}{' '}
        학습 파일에는 저장되지 않습니다.
      </small>
      <div className="actions">
        <button disabled={busy} onClick={() => edit(info.node)}>
          <PencilLine size={15} />
          {repairDetails[info.node] ? '노드 설정' : local ? '설정 편집' : '프롬프트 편집'}
        </button>
        <button
          className="primary"
          disabled={busy || blocked || !!backendError}
          onClick={() => d.submit('run')}
        >
          <Play size={15} />
          실행
        </button>
      </div>
    </>
  ) : null
  return (
    <Dialog
      className="debug-dialog"
      close={close}
      footer={footer}
      title={
        <>
          <Bug size={19} />
          노드 디버깅 <small>· {draft.version}</small>
        </>
      }
    >
      {d.error && <Notice error>{d.error}</Notice>}
      {d.running && status ? (
        <div role="status" className="trial-running">
          <LoaderCircle className="spin" size={30} />
          <h3>
            {status.state === 'stopping'
              ? '현재 요청이 끝나면 중지합니다.'
              : label(status.stage) + ' 진행 중'}
          </h3>
          <p>
            {sample.sample_id} · {label(d.node)} · {modes.find((m) => m.id === mode)?.title}{' '}
            {status.attempt > 0 && ' · ' + status.attempt + '차'}
          </p>
          <small>창을 닫아도 디버깅은 계속됩니다.</small>
        </div>
      ) : !info ? (
        <>
          <Wait error={d.inspectError} />
          {d.inspectError && (
            <div className="actions">
              {changeSample}
              {pinned ? pinButton : <button onClick={d.unpin}>다시 확인</button>}
            </div>
          )}
        </>
      ) : (
        <>
          <div className="debug-sample">
            <TrialImages url={url} run={sample.run} id={sample.job_id} images={info.images} />
            <div>
              <h3>
                {sample.sample_id}{' '}
                <small>
                  {kindName(info.kind)} · {sample.run || 'train.jsonl'}
                  {sample.profile && ' · ' + sample.profile}
                </small>
              </h3>
              {info.question && <p>{info.question}</p>}
            </div>
            {changeSample}
          </div>
          <div className="debug-settings">
            <div className="debug-controls">
              <label>
                실행 노드{' '}
                <span className="debug-source">
                  {pinned
                    ? '고정된 입력'
                    : info.source === 'trial'
                      ? '직전 테스트'
                      : info.source === 'checkpoint'
                        ? '기존 실행'
                        : '새 샘플'}
                </span>
                <Select
                  aria-label="실행 노드"
                  value={info.node}
                  disabled={locked}
                  onChange={(e) => d.target(e.target.value)}
                >
                  {info.nodes.map((id) => (
                    <option key={id} value={id}>
                      {label(id)}
                    </option>
                  ))}
                </Select>
              </label>
              {pinButton}
            </div>
            <div className="debug-modes" role="group" aria-label="실행 모드">
              {modes.map(({ id, name, title, icon: Icon }) => (
                <button
                  key={id}
                  aria-label={name}
                  aria-pressed={id === mode}
                  onClick={() => d.setMode(id)}
                  disabled={busy || (pinned && (id === 'to' || id === 'all'))}
                >
                  <Icon size={18} />
                  <span>
                    {title}
                    <small>{name}</small>
                  </span>
                </button>
              ))}
            </div>
            <div className="between debug-route">
              <span>{chain.map(label).join(' → ')}</span>
              <small>모델 호출 최대 {calls}회</small>
            </div>
            {!!ranges.length && (
              <small>
                {mode === 'all'
                  ? '구간별 롤아웃 · ' +
                    ranges
                      .map((r) => label(r.input) + ' → ' + label(r.output) + ' ×' + r.count)
                      .join(' · ')
                  : '부분 실행은 한 번만 진행합니다. 롤아웃과 채점은 전체 경로에서 실행하세요.'}
              </small>
            )}
            {pinned ? (
              <small className="debug-fixed">
                <Pin size={13} />
                같은 입력과 기존 결과를 유지합니다. 다른 노드나 샘플을 선택하려면 고정을 해제하세요.
              </small>
            ) : (
              <small>
                데이터셋마다 최근 샘플 한 건만 캐시합니다.{' '}
                {isolated
                  ? '입력을 고정하면 프롬프트를 수정한 뒤에도 같은 입력으로 비교할 수 있습니다.'
                  : '원본 샘플에서 시작합니다. 입력을 고정하면 ‘이 노드만’으로 전환됩니다.'}
              </small>
            )}
          </div>
          {blocked && (
            <Notice>
              {info.issue || '이 노드의 입력이 없습니다. 먼저 ‘여기까지’로 실행하세요.'}
            </Notice>
          )}
          {backendError && <Notice error>{backendError}</Notice>}
          {status?.state === 'stopped' && <Notice>실행을 중지했습니다.</Notice>}
          <DebugResults info={info} result={status?.result} stale={d.stale} isolated={isolated} />
        </>
      )}
    </Dialog>
  )
}
