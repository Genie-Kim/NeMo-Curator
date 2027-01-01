import { registry } from './registry'
import { useEffect, useMemo, useState } from 'react'
import { Bug, History, Save, FlaskConical, PencilLine, Layers3, ListFilter, Sparkles } from 'lucide-react'
import { datasetUrl, type Detail, useData, type Workflow } from './api'
import { draftOf, type Draft, type Recipe } from './editor-api'
import { Dialog, Notice, Wait } from './ui'
import { NodeEditor } from './NodeEditor'
import { Flow } from './Flow'
import { stageTitle, workflowError } from './workflow'
import { patchPipeline } from './node/fields'
import { Versions, SaveVersion } from './Versions'
import { TrialDialog, useTrial } from './Trial'
import { DebugDialog } from './DebugDialog'
import { useDebug } from './debug-api'
import { rolloutIssue } from './rollout'
import { RsiDialog } from './RsiDialog'
import { useRsi } from './rsi-api'
import { RolloutEditor } from './RolloutEditor'
import { CurationEditor } from './CurationEditor'

type Props = {
  dataset: Detail
  demo: boolean
  initial: string
  refresh: () => void
  close: () => void
}

function changes(base: Recipe, draft: Draft) {
  const changed = new Set<string>()
  const before = base.settings,
    now = draft.settings
  const different = (a: unknown, b: unknown) => JSON.stringify(a) !== JSON.stringify(b)
  for (const [k, v] of Object.entries(draft.templates)) {
    if (base.templates[k] !== v) changed.add(k)
  }
  if (
    before.pipeline.workers !== now.pipeline.workers ||
    before.pipeline.profile_mode !== now.pipeline.profile_mode
  )
    changed.add('loading')
  if (before.pipeline.tolerance !== now.pipeline.tolerance) changed.add('check-solve')
  if (different(before.pipeline.rollouts ?? [], now.pipeline.rollouts ?? []))
    changed.add('exporting')
  const profile =
    different(before.pipeline.profiles, now.pipeline.profiles) || changed.has('profile')
  const defaults = {
    teacher: different(before.teacher, now.teacher),
    judge: different(before.judge, now.judge),
  }
  for (const { op: stage, role, repeated } of Object.values(registry.nodes)) {
    if (!role || repeated) continue
    const prior = before.pipeline.node_models?.[stage]
    const next = now.pipeline.node_models?.[stage]
    if (
      (profile && stage !== 'judge_conditions') ||
      different(prior, next) ||
      (!next && defaults[role])
    )
      changed.add(stage)
  }
  const graph = now.pipeline.workflow!
  const original = before.pipeline.workflow ?? base.default_workflow
  const links = (g: Workflow, id: string) =>
    g.edges.filter((e) => e.source === id || e.target === id)
  for (const node of graph.nodes) {
    const spec = registry.nodes[node.op]
    const role = spec?.repeated ? spec.role : null
    if (
      different(
        original.nodes.find((n) => n.id === node.id),
        node,
      ) ||
      different(links(original, node.id), links(graph, node.id)) ||
      (role && (profile || (!node.model && defaults[role])))
    )
      changed.add(node.id)
  }
  return {
    changed,
    dirty:
      changed.size > 0 ||
      defaults.teacher ||
      defaults.judge ||
      different(original, graph) ||
      different(before.pipeline.curation ?? null, now.pipeline.curation ?? null),
  }
}

const stageName = (stage: string) =>
  stageTitle(stage) +
  (stage.startsWith('check-') ? ' · ' + (stage === 'check-solve' ? '풀이' : '캡션') : '')

export default function PipelineEditor(props: Props) {
  const url = datasetUrl(props.dataset.name)
  const recovery = props.initial === 'recover'
  const { data, error } = useData<Recipe>(recovery ? '' : url + '/recipe')
  if (recovery)
    return (
      <Versions
        url={url}
        close={props.close}
        message=""
        discard={() => true}
        loaded={() => {
          props.refresh()
          props.close()
        }}
      />
    )
  if (!data)
    return (
      <Dialog title="파이프라인 편집" close={props.close}>
        <Wait error={error} />
      </Dialog>
    )
  return <Editing {...props} url={url} source={data} />
}

function Editing({
  dataset,
  initial,
  close,
  refresh,
  demo,
  url,
  source,
}: Props & { url: string; source: Recipe }) {
  const [base, setBase] = useState(source)
  const [draft, setDraft] = useState<Draft>(() => draftOf(source))
  const [node, select] = useState(() =>
    draft.settings.pipeline.workflow!.nodes.some((n) => n.id === initial) ? initial : '',
  )
  const [panel, open] = useState<
    'save' | 'versions' | 'trial' | 'debug' | 'rollout' | 'curation' | 'rsi' | ''
  >('')
  const [message, tell] = useState(
    initial && !node
      ? '활성 버전에 이 노드가 없습니다. 버전 관리에서 실행 당시 버전을 불러올 수 있습니다.'
      : '',
  )
  const { workflow, rollouts = [], curation } = draft.settings.pipeline
  const invalidRollout = rolloutIssue(workflow!, rollouts)
  const issue = workflowError(workflow!) || invalidRollout
  const trial = useTrial(url)
  const rsi = useRsi(url)
  const debug = useDebug(url, draft, panel === 'debug')
  const { changed, dirty } = useMemo(() => changes(base, draft), [base, draft])
  const active = dataset.active || base.active
  // Task defaults belong to the version loaded in the editor.
  const config = useMemo(
    () => ({
      ...draft.settings,
      pipeline: { ...base.task, ...draft.settings.pipeline },
    }),
    [base.task, draft.settings],
  )
  const confirmDiscard = () => !dirty || window.confirm('저장하지 않은 변경 사항을 버리시겠어요?')
  useEffect(() => {
    if (!dirty) return
    const warn = (e: BeforeUnloadEvent) => {
      e.preventDefault()
      e.returnValue = true
    }
    window.addEventListener('beforeunload', warn)
    return () => window.removeEventListener('beforeunload', warn)
  }, [dirty])
  const replace = (next: Recipe, reason: 'save' | 'load' | 'activate') => {
    setBase(next)
    setDraft(draftOf(next))
    refresh()
    select('')
    tell(
      reason === 'activate'
        ? next.version + ' 버전이 다음 실행의 기본값입니다.'
        : reason === 'save'
          ? next.version + ' 버전을 저장했습니다. 활성화하려면 버전 관리에서 선택하세요.'
          : '',
    )
    open(reason === 'save' ? 'versions' : '')
  }
  const dismiss = () => open('')
  const test = (
    <button
      disabled={(!!issue || debug.busy || rsi.busy) && !trial.busy}
      title={issue || undefined}
      onClick={() => open('trial')}
    >
      <FlaskConical size={16} />
      {trial.busy ? '테스트 진행 중' : '샘플 테스트'}
    </button>
  )
  const debugButton = node !== 'loading' && node !== 'exporting' && (
    <button
      disabled={(!!issue || trial.busy || rsi.busy) && !debug.busy}
      title={issue || (trial.busy ? '샘플 테스트가 끝난 후 실행하세요.' : undefined)}
      onClick={() => {
        debug.open(node)
        open('debug')
      }}
    >
      <Bug size={16} />
      {debug.busy ? '디버깅 중' : '노드 디버깅'}
    </button>
  )
  const save = (
    <button
      className="primary"
      disabled={!!issue}
      title={issue || undefined}
      onClick={() => open('save')}
    >
      <Save size={16} />새 버전 저장
    </button>
  )
  return (
    <>
      <Dialog
        className="editor-shell"
        title={'파이프라인 편집 · ' + dataset.name}
        close={() => {
          if (confirmDiscard()) close()
        }}
      >
        <div className="between edit-bar">
          <div className="actions edit-meta">
            <PencilLine size={16} />
            <b>{draft.version}</b>
            {dirty && <em>수정 중</em>}
            <span>
              활성 버전 <b>{active}</b>
            </span>
          </div>
          <div className="actions">
            <button
              onClick={() => {
                tell('')
                open('versions')
              }}
            >
              <History size={16} />
              버전 관리
            </button>
            <button className={curation ? 'settings-enabled' : ''} onClick={() => open('curation')}>
              <ListFilter size={16} />
              배치 정제 설정
            </button>
            <button
              aria-label="롤아웃 설정"
              className={rollouts.length ? 'settings-enabled' : ''}
              onClick={() => open('rollout')}
            >
              <Layers3 size={16} />
              롤아웃 설정 {!!rollouts.length && <b>{rollouts.length}구간</b>}
            </button>
            {debugButton}
            {test}
            <button disabled={(trial.busy || debug.busy) && !rsi.busy} onClick={() => open('rsi')}>
              <Sparkles size={16} />
              {rsi.busy ? '최적화 진행 중' : 'AI로 최적화'}
            </button>
            {save}
          </div>
        </div>
        {invalidRollout && <Notice error>{invalidRollout}</Notice>}
        {message && (
          <p role="status" className="edit-message">
            {message}
          </p>
        )}
        <Flow
          key={draft.version}
          config={config}
          templates={draft.templates}
          run={null}
          select={select}
          changed={changed}
          defaultWorkflow={base.default_workflow}
          onWorkflowChange={(workflow) => {
            tell('')
            setDraft((previous) => patchPipeline(previous, { workflow }))
          }}
        />
      </Dialog>
      {node && (
        <Dialog
          side
          className="edit-node"
          title={stageName(node) + ' 편집'}
          close={() => select('')}
          footer={
            <>
              <button onClick={() => select('')}>편집 완료</button>
              {debugButton}
              {test}
              {save}
            </>
          }
        >
          <div className="between edit-context">
            <span>
              기준 버전 <b>{draft.version}</b>
            </span>
            {changed.has(node) && <em>수정 중</em>}
          </div>
          <NodeEditor
            key={node}
            stage={node}
            draft={draft}
            fields={base.fields}
            update={(v) => {
              tell('')
              setDraft(v)
            }}
          />
        </Dialog>
      )}
      {panel === 'curation' && (
        <CurationEditor
          settings={curation}
          sft={base.task.sft}
          close={dismiss}
          apply={(curation) => {
            setDraft(patchPipeline(draft, { curation }))
            tell('')
            dismiss()
          }}
        />
      )}
      {panel === 'rollout' && (
        <RolloutEditor
          draft={draft}
          demo={demo}
          close={dismiss}
          apply={(rollouts) => {
            setDraft(patchPipeline(draft, { rollouts }))
            tell('')
            dismiss()
          }}
        />
      )}
      {panel === 'debug' && (
        <DebugDialog
          session={debug}
          url={url}
          dataset={dataset}
          draft={draft}
          demo={demo}
          close={dismiss}
          edit={(id) => {
            select(id)
            dismiss()
          }}
        />
      )}
      {panel === 'save' && (
        <SaveVersion url={url} draft={draft} close={dismiss} saved={(v) => replace(v, 'save')} />
      )}
      {panel === 'versions' && (
        <Versions
          url={url}
          base={base}
          close={dismiss}
          message={message}
          discard={confirmDiscard}
          loaded={replace}
        />
      )}
      {panel === 'rsi' && (
        <RsiDialog
          url={url}
          draft={draft}
          demo={demo}
          issue={issue || dataset.backend_issue}
          session={rsi}
          close={dismiss}
          versions={() => {
            tell('')
            open('versions')
          }}
        />
      )}
      {panel === 'trial' && (
        <TrialDialog
          url={url}
          dataset={dataset}
          original={base.settings.pipeline.workflow ?? base.default_workflow}
          draft={draft}
          node={node}
          trial={trial}
          demo={demo}
          close={dismiss}
          save={() => open('save')}
        />
      )}
    </>
  )
}
