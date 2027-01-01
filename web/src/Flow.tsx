import { registry } from './registry'
import { Fragment, useState, useMemo, useCallback, useEffect } from 'react'
import {
  ReactFlow,
  BaseEdge,
  MarkerType,
  Handle,
  Position,
  Background,
  Controls,
  useNodesState,
  type Node,
  type NodeProps,
  type Edge,
  type EdgeProps,
  type ReactFlowInstance,
} from '@xyflow/react'
import {
  ArrowDown,
  AlertTriangle,
  MousePointer2,
  WandSparkles,
  ChevronRight,
  ClipboardCheck,
  ScanSearch,
  FileOutput,
  Image,
  Database,
  Sparkles,
  ListChecks,
  FileText,
  Hash,
  RotateCw,
  Code2,
  Maximize2,
  X,
  Settings2,
  PencilLine,
  type LucideIcon,
} from 'lucide-react'
import {
  type Config,
  type Run,
  type Model,
  type Workflow,
  type WorkflowNode,
  num,
  framework,
} from './api'
import { Dialog, CopyText, Notice } from './ui'
import { RolloutSummary } from './Rollouts'
import { CurationSummary } from './Curation'
import { judgeCount, rangeMarkers, type RangeMarker } from './rollout'
import { GraphContext, NodeTools, useGraphEdit } from './workflow-tools'
import {
  branches,
  branchName,
  connect,
  has,
  path,
  repairDetails,
  stageTitle,
  workflowError,
  type Wire,
  type Branch,
} from './workflow'
import '@xyflow/react/dist/style.css'

type Step = {
  id: string
  stage: string
  group: string
  icon: LucideIcon
  title: string
  hint: string
  role: string
  explanation: string
  retry?: string
  model?: Model
  prompt?: string
}
type Card = Node<{ step: Step; count: number; changed?: boolean; marker?: RangeMarker }, 'step'>
function RangeBadge({ marker: m }: { marker?: RangeMarker }) {
  if (!m) return null
  return (
    <small className="rollout-marker" data-range={m.index}>
      {m.input && '입력 → '}구간 {m.index} ×{m.count}
      {m.output && ' → 출력'}
    </small>
  )
}
function StepCard({ data, selected }: NodeProps<Card>) {
  const { step: s, count, marker } = data
  return (
    <div className={`node ${s.group} ${selected ? 'chosen' : ''} ${count ? 'active-node' : ''}`}>
      <NodeTools id={s.id} />
      {s.id !== 'loading' && (
        <Handle
          type="target"
          position={Position.Left}
          data-range={marker?.input ? marker.index : undefined}
        />
      )}
      <div className="node-top">
        <span>
          <s.icon size={17} />
        </span>
        <b>{s.title}</b>
        {data.changed && <em className="changed-dot" aria-label="수정됨" />}
      </div>
      <div className="node-body">
        <p>{s.hint}</p>
        <div className="between">
          <small>{s.role}</small>
          {s.model ? <FileText size={15} /> : <Settings2 size={15} />}
        </div>
      </div>
      {count > 0 && <span className="node-count">{count}건 처리 중</span>}
      <RangeBadge marker={marker} />
      {s.id !== 'exporting' && (
        <Handle
          type="source"
          position={Position.Right}
          data-range={marker?.output ? marker.index : undefined}
        />
      )}
    </div>
  )
}
const nodeTypes = { step: StepCard }
function describe(config: Config, node: WorkflowNode, run?: Run | null): Step {
  const p = config.pipeline,
    ref = p.conditioning === 'reference'
  const { id, op } = node
  const base = { id, stage: id, title: stageTitle(id) }
  if (op === 'loading')
    return {
      ...base,
      group: 'input',
      icon: Database,
      hint: run?.rows ? num(run.rows) + '개 샘플' : 'train.jsonl',
      role: 'Input',
      explanation:
        run && (run.total > run.rows || p.candidates > 1)
          ? '이전 실행 방식으로 생성된 기록입니다. 샘플별 작업 수와 시도 횟수는 샘플 및 결과에서 확인하세요.'
          : '입력 검증과 중복 제거 후 샘플마다 이미지 1~2장을 함께 처리합니다. 한 샘플에 파이프라인을 한 번 실행하고, 루브릭을 설정한 롤아웃 구간만 반복합니다.',
    }
  if (op === 'exporting')
    return {
      ...base,
      group: 'output',
      icon: FileOutput,
      hint: run?.curation
        ? num(run.curation.exported) + '건 저장'
        : run?.total
          ? num(run.counts.accepted) + '건 채택'
          : 'JSONL',
      role: 'Output',
      explanation:
        (p.curation ? '검수와 출력 정제를 통과한 결과를 ' : '검사를 통과한 최종 결과를 ') +
        (p.sft && p.captions.length
          ? '유형에 따라 sft.jsonl 또는 pretrain.jsonl'
          : p.sft
            ? 'sft.jsonl'
            : 'pretrain.jsonl') +
        '에 저장합니다. 후보와 검수 내역은 audit.jsonl에 기록합니다.',
    }
  if (op === 'normalize-answer')
    return {
      ...base,
      group: 'local',
      icon: Hash,
      hint: '숫자만 요청한 질문',
      role: 'Local',
      explanation: repairDetails[op],
    }
  if (op.startsWith('check-')) {
    const qa = op === 'check-solve'
    return {
      ...base,
      stage: 'check',
      group: 'local',
      icon: ListChecks,
      hint: qa ? '정답 · 근거 · 형식' : '빈 캡션 · 형식',
      role: 'Local',
      explanation:
        (qa
          ? '정답과 별칭을 대조하고 이미지별 근거를 확인합니다. 허용 오차는 ' +
            p.tolerance +
            '입니다.'
          : '비어 있는 문장과 숨은 추론 태그를 검사합니다.') +
        (ref ? ' 참조 정보의 출처를 노출한 후보를 걸러냅니다.' : '') +
        ' 프로필이 있다면 길이와 언어, 필수 용어도 검사합니다.',
    }
  }
  const teacher = registry.nodes[op]?.role === 'teacher'
  const model = node.model || p.node_models?.[id] || (teacher ? config.teacher : config.judge)
  const llm = { ...base, model, hint: model.model, role: teacher ? 'Teacher' : 'Judge' }
  if (op === 'retry-solve')
    return { ...llm, group: 'rewrite', icon: RotateCw, explanation: repairDetails[op] }
  if (op === 'solve' || op === 'caption')
    return {
      ...llm,
      group: op,
      icon: op === 'solve' ? Sparkles : Image,
      retry: run && p.blind_retry ? 'retry_' + op : undefined,
      explanation: ref
        ? op === 'solve'
          ? '정답과 힌트를 참고해 이미지와 질문만으로 이해할 수 있는 풀이를 생성합니다.'
          : '필수 사실과 위치 조건을 참고해 이미지에 근거한 캡션을 생성합니다.'
        : '비공개 참조를 제공하지 않고 이미지를 바탕으로 생성합니다.',
    }
  if (registry.nodes[op]?.repeated)
    return {
      ...llm,
      group: teacher ? 'rewrite' : 'judge',
      icon: teacher ? WandSparkles : ScanSearch,
      prompt: node.prompt || undefined,
      explanation: teacher
        ? '이미지와 직전 생성 결과를 바탕으로 문장을 다시 씁니다. 정답과 비공개 조건은 전달하지 않습니다.'
        : '추가 지시문에 따라 이미지와 직전 생성 결과를 검수합니다. 정답과 비공개 조건은 전달하지 않습니다.',
    }
  return {
    ...llm,
    group: 'judge',
    icon: op === 'judge_conditions' ? ClipboardCheck : ScanSearch,
    explanation:
      op === 'judge_conditions'
        ? '캡션에 들어가야 할 사실이 이미지와 일치하는지, 위치와 필수 내용이 정확한지 따로 확인합니다.'
        : '정답과 힌트를 숨긴 상태에서 이미지와 생성 후보를 대조합니다. 시각적 근거, 논리와 질문 충족 여부를 확인합니다.' +
          (ref ? ' 독립적인 서술인지, 주어진 조건을 언급했는지도 검사합니다.' : ''),
  }
}

// A straight edge across another card makes a reordered path look unchanged.
// Use separate lanes for outgoing and returning wires on the same row.
function Detour({
  id,
  sourceX: sx,
  sourceY: sy,
  targetX: tx,
  targetY: ty,
  data,
  ...edge
}: EdgeProps) {
  const direction = tx < sx ? -1 : 1
  const lane =
    direction > 0
      ? Math.min(sy, ty) - Number(data?.offset)
      : Math.max(sy, ty) + Number(data?.offset)
  const path = [
    `M ${sx} ${sy} C ${sx + 38} ${sy} ${sx + 6} ${lane} ${sx + 24 + direction * 18} ${lane}`,
    `H ${tx - 24 - direction * 18} C ${tx - 6} ${lane} ${tx - 38} ${ty} ${tx} ${ty}`,
  ].join(' ')
  return (
    <BaseEdge
      id={id}
      path={path}
      style={edge.style}
      markerEnd={edge.markerEnd}
      interactionWidth={edge.interactionWidth}
    />
  )
}
const edgeTypes = { detour: Detour }

function recipe(graph: Workflow, config: Config, run: Run | null, changed?: Set<string>) {
  const markers = rangeMarkers(graph, config.pipeline.rollouts)
  const steps = graph.nodes.map<Card>((node) => {
    const step = describe(config, node, run)
    const stage = step.stage
    const count =
      (stage === 'check' && run?.checks ? run.checks[node.id] || 0 : run?.stages[stage] || 0) +
      (step.retry ? run?.stages[step.retry] || 0 : 0)
    return {
      id: node.id,
      type: 'step',
      data: { step, count, changed: changed?.has(node.id), marker: markers.get(node.id) },
      position: { x: node.x, y: node.y },
      ariaLabel: step.title,
    }
  })
  const edges = graph.edges.map<Edge>(({ source, target }) => {
    const from = steps.find((s) => s.id === source)!.position
    const to = steps.find((s) => s.id === target)!
    const active = !!to.data.count
    const back = to.position.x < from.x + 174
    const crossing = steps.some(
      ({ position }) =>
        position.x > from.x && position.x < to.position.x && Math.abs(from.y - position.y) < 120,
    )
    const detour = (back || crossing) && Math.abs(from.y - to.position.y) < 145
    const range = markers.get(source)?.index
    const color = active
      ? 'var(--primary)'
      : range && range === markers.get(target)?.index
        ? range === 1
          ? 'var(--primary)'
          : 'var(--ok)'
        : 'var(--edge)'
    return {
      id: source + ':' + target,
      type: detour ? 'detour' : back ? 'smoothstep' : 'default',
      data: { offset: 92 + 18 * (Math.abs(Math.round(from.x / 230)) % 2) },
      source,
      target,
      animated: active,
      ariaLabel: stageTitle(source) + ' → ' + stageTitle(target),
      markerEnd: { type: MarkerType.ArrowClosed, width: 14, height: 14, color },
      interactionWidth: 22,
      style: { stroke: color, strokeWidth: 2.2 },
    }
  })
  return { steps, edges }
}
function StepDetail({
  step: s,
  templates,
  run,
  close,
  edit,
}: {
  step: Step
  templates: Record<string, string>
  run?: Run | null
  close: () => void
  edit?: () => void
}) {
  const [op, set] = useState(s.stage)
  const guidance = templates.guidance ? JSON.parse(templates.guidance)[op] : null
  const prompt = s.prompt || templates[op]
  return (
    <Dialog side title={s.title} close={close}>
      <div className="facts">
        <span>{s.role}</span>
        <b>{s.model?.model || '로컬 처리'}</b>
        {s.model?.effort && (
          <>
            <span>추론 강도</span>
            <b>{s.model.effort}</b>
          </>
        )}
        {s.model?.temperature != null && (
          <>
            <span>Temperature</span>
            <b>{s.model.temperature}</b>
          </>
        )}
        {s.model?.max_tokens != null && (
          <>
            <span>Max tokens</span>
            <b>{num(s.model.max_tokens)}</b>
          </>
        )}
        {run?.hash && (
          <>
            <span>파이프라인 버전</span>
            <b>
              {run.version} · {(run.recipe_hash ?? run.hash).slice(0, 10)}
            </b>
          </>
        )}
      </div>
      <p>{s.explanation}</p>
      {edit && s.stage !== 'exporting' && (
        <button onClick={edit}>
          <PencilLine size={16} />
          활성 버전에서 이 노드 편집
        </button>
      )}
      {prompt && (
        <>
          <div className="between">
            <h3>에이전트 프롬프트</h3>
            <CopyText text={prompt} />
          </div>
          {s.retry && (
            <div className="switch">
              {[s.stage, s.retry].map((k, i) => (
                <button key={k} className={op === k ? 'selected' : ''} onClick={() => set(k)}>
                  {i ? '참조 없는 재시도' : '첫 생성'}
                </button>
              ))}
            </div>
          )}
          <small className="muted">
            {s.prompt
              ? '노드 지시문 · ' + op
              : (run?.hash ? '실행 시 저장한 템플릿' : '활성 템플릿') + ' · ' + op + '.txt'}
          </small>
          <pre className="prompt">
            {s.prompt ||
              prompt
                .split(/(\$\{[a-z_]+\}|\$[a-z_]+)/g)
                .map((part, i) => (i % 2 ? <mark key={i}>{part}</mark> : part))}
          </pre>
          {guidance && (
            <>
              <h3>최적화 지시문</h3>
              <pre>{JSON.stringify(guidance, null, 2)}</pre>
            </>
          )}
          {templates.profile && op !== 'judge_conditions' && (
            <>
              <h3>출력 프로필 템플릿</h3>
              <pre>{templates.profile}</pre>
            </>
          )}
        </>
      )}
      {s.stage === 'exporting' && run?.total ? (
        <Notice>
          처리된 작업 중 채택 {num(run.counts.accepted)}건, 반려 {num(run.counts.rejected)}건, 실패{' '}
          {num(run.counts.failed)}건
        </Notice>
      ) : null}
    </Dialog>
  )
}
// Leave room above the top row for node actions and status badges.
const fit = { padding: { top: '42px', bottom: '38px', x: 0.075 }, maxZoom: 1.2 } as const

type Props = {
  config: Config
  templates: Record<string, string>
  run: Run | null
  edit?: (id: string) => void
  select?: (id: string) => void
  changed?: Set<string>
  onWorkflowChange?: (workflow: Workflow) => void
  defaultWorkflow?: Workflow
}

export function Flow(props: Props) {
  const graph = props.config.pipeline.workflow
  if (!graph) return <Notice error>파이프라인 구성을 불러오지 못했습니다.</Notice>
  return <Graph {...props} graph={graph} />
}

function Graph({
  graph,
  config,
  templates,
  run,
  edit,
  select,
  changed,
  onWorkflowChange,
  defaultWorkflow,
}: Props & { graph: Workflow }) {
  const [large, setLarge] = useState(false)
  const [readRollout, showRollout] = useState(false)
  const ranges = config.pipeline.rollouts ?? []
  const [branch, setBranch] = useState<Branch>('solve')
  const [id, setId] = useState('')
  const [warning, warn] = useState('')
  const active = branches.filter((b) => has(graph, b))
  const visible = active.includes(branch) ? branch : active[0]
  const tools = useGraphEdit(graph, defaultWorkflow, onWorkflowChange)
  const editing = !!tools
  const pick = (node: string) => (select && node !== 'exporting' ? select(node) : setId(node))
  const { steps, edges } = useMemo(
    () => recipe(graph, config, run, changed),
    [graph, config, run, changed],
  )
  const [nodes, setNodes, change] = useNodesState<Card>(steps)
  const [editor, setEditor] = useState<ReactFlowInstance<Card, Edge>>()
  const init = useCallback((i: ReactFlowInstance<Card, Edge>) => setEditor(i), [])
  useEffect(() => {
    setNodes((old) =>
      steps.map((s) => {
        const prev = old.find((n) => s.id === n.id)
        if (!prev) return s
        return { ...prev, data: s.data, position: editing ? s.position : prev.position }
      }),
    )
  }, [steps, setNodes, editing])
  useEffect(() => {
    if (!editor) return
    const resize = () => editor.fitView(fit)
    const timer = window.setTimeout(resize, 80)
    const escape = (e: KeyboardEvent) => {
      if (e.key !== 'Escape' || !large) return
      const modal = document.querySelector('dialog[open]:not(.editor-shell)')
      if (modal || (!editing && document.querySelector('dialog[open]'))) return
      e.preventDefault()
      setLarge(false)
    }
    window.addEventListener('resize', resize)
    window.addEventListener('keydown', escape)
    return () => {
      clearTimeout(timer)
      window.removeEventListener('resize', resize)
      window.removeEventListener('keydown', escape)
    }
  }, [editor, large, steps.length, editing])
  useEffect(() => {
    if (!warning) return
    const timer = window.setTimeout(() => warn(''), 3500)
    return () => clearTimeout(timer)
  }, [warning])
  const link = (wire: Wire, previous?: Wire) => {
    const next = connect(graph, wire, previous)
    warn(
      next
        ? ''
        : '이 방향으로 연결할 수 없습니다. 입력에서 생성 노드로 시작하고 순환 연결을 피하세요.',
    )
    if (next) tools?.change(next)
  }
  const error = tools ? workflowError(graph) : ''
  const sequence = ['loading', ...path(graph, visible), 'exporting']
  const vertical = error ? steps : sequence.map((key) => steps.find((s) => s.id === key)!)
  const step = steps.find((x) => x.id === id)?.data.step
  return (
    <GraphContext.Provider value={tools}>
      <section className={`panel flow ${large ? 'fullscreen' : ''} ${tools ? 'wiring' : ''}`}>
        <div className="between flow-title">
          <div className="actions">
            <Code2 size={18} />
            <b>{framework(config.pipeline.backend)}</b>
            <i />
            <span>
              {config.pipeline.conditioning === 'reference' ? '조건부 생성' : '블라인드 생성'}
            </span>
            <i />
            {run && (run.total > run.rows || config.pipeline.candidates > 1) ? (
              <span>이전 실행 방식</span>
            ) : (
              <span>샘플당 1회 실행</span>
            )}
            {!!ranges.length && (
              <button className="small settings-enabled" onClick={() => showRollout(true)}>
                롤아웃 {ranges.length}구간
                {!!run?.stages.score_rollout && ' · ' + run.stages.score_rollout + '건 채점 중'}
              </button>
            )}
          </div>
          <div className="actions flow-actions">
            {tools?.toolbar}
            {edit && (
              <button className="small" onClick={() => edit('')}>
                <PencilLine size={15} />
                파이프라인 편집
              </button>
            )}
            <button
              className="bare"
              aria-label={large ? '전체 화면 닫기' : '전체 화면'}
              title={large ? '전체 화면 닫기' : '전체 화면'}
              onClick={() => setLarge(!large)}
            >
              {large ? <X /> : <Maximize2 />}
            </button>
          </div>
        </div>
        <CurationSummary
          settings={config.pipeline.curation}
          sft={config.pipeline.sft}
          counts={run?.curation}
        />
        <div className="compact-steps">
          {active.length > 1 && !error && (
            <div className="switch">
              {active.map((k) => (
                <button
                  key={k}
                  className={k === visible ? 'selected' : ''}
                  onClick={() => setBranch(k)}
                >
                  {branchName(k)}
                </button>
              ))}
            </div>
          )}
          {vertical.map(({ data: { step: s, count, marker } }, i) => (
            <Fragment key={s.id}>
              {i > 0 && !error && <ArrowDown size={20} />}
              <div className="mobile-workflow-row">
                <button className={'node compact-step ' + s.group} onClick={() => pick(s.id)}>
                  <span>
                    <s.icon size={18} />
                  </span>
                  <div className="node-top">
                    <b>{s.title}</b>
                    <small>
                      {s.role} · {s.hint}
                    </small>
                    <RangeBadge marker={marker} />
                  </div>
                  {count > 0 && <em>{count}건 처리 중</em>}
                  {changed?.has(s.id) && <em>수정됨</em>}
                  <ChevronRight size={15} />
                </button>
                <NodeTools id={s.id} mobile />
              </div>
            </Fragment>
          ))}
        </div>
        <div className="canvas">
          <ReactFlow<Card>
            nodes={nodes}
            edges={edges}
            onNodesChange={(changes) => {
              change(changes)
              if (!tools) return
              const dragged = new Map<string, { x: number; y: number }>()
              for (const c of changes)
                if (c.type === 'position' && c.position && c.dragging === false)
                  dragged.set(c.id, { x: Math.round(c.position.x), y: Math.round(c.position.y) })
              if (dragged.size)
                tools.change({
                  ...graph,
                  nodes: graph.nodes.map((n) => ({ ...n, ...dragged.get(n.id) })),
                })
            }}
            nodeTypes={nodeTypes}
            edgeTypes={edgeTypes}
            nodesConnectable={!!tools}
            edgesReconnectable={!!tools}
            edgesFocusable={!!tools}
            onConnect={(wire) => link(wire)}
            onReconnect={(edge, wire) => link(wire, edge)}
            onEdgeClick={tools ? (_, edge) => tools.open(edge) : undefined}
            deleteKeyCode={null}
            nodesDraggable
            fitView
            fitViewOptions={fit}
            minZoom={0.1}
            maxZoom={2}
            nodeExtent={[
              [-100000, -100000],
              [100000, 100000],
            ]}
            onInit={init}
            onNodeClick={(_, n) => pick(n.id)}
            onKeyDown={(e) => {
              if (e.key !== 'Enter' && e.key !== ' ') return
              const target = e.target as HTMLElement
              const n = target.closest('.react-flow__node')
              if (n) pick(n.getAttribute('data-id') || '')
              const edge = edges.find(
                (edge) => edge.id === target.closest('.react-flow__edge')?.getAttribute('data-id'),
              )
              if (edge) tools?.open(edge)
            }}
            zoomOnScroll={!!tools}
            panOnScroll={false}
            preventScrolling={!!tools}
          >
            <Background gap={19} size={1.2} color="var(--dots)" />
            <Controls showInteractive={false} fitViewOptions={fit} />
          </ReactFlow>
        </div>
        <div className="panel-foot">
          {error || warning ? (
            <span role="alert" className="red">
              <AlertTriangle size={16} />
              {error || warning}
            </span>
          ) : tools ? (
            <>
              <span className="wire-help">
                <MousePointer2 size={16} />
                노드 클릭으로 설정을 열고 화살표로 순서를 바꾸세요. 양쪽 포트를 드래그해 연결하거나
                선을 클릭해 편집할 수 있습니다.
              </span>
              <span className="touch-help">
                <MousePointer2 size={16} />
                노드를 눌러 설정을 열고 화살표로 순서를 바꾸세요. 전체 화면에서는 선을 직접 연결할
                수 있습니다.
              </span>
            </>
          ) : (
            <span>
              <FileText size={15} />
              노드를 선택하면 단계 설정과 프롬프트를 볼 수 있습니다.
            </span>
          )}
        </div>
      </section>
      {tools?.dialog}
      {readRollout && !!ranges.length && (
        <Dialog title="롤아웃 채점 기준" close={() => showRollout(false)}>
          <RolloutSummary ranges={ranges} expanded />
          {ranges.some(judgeCount) && <small>LLM Judge 모델 · {config.judge.model}</small>}
        </Dialog>
      )}
      {step && (
        <StepDetail
          key={step.id}
          step={step}
          templates={templates}
          run={run}
          edit={
            edit
              ? () => {
                  setId('')
                  edit(step.id)
                }
              : undefined
          }
          close={() => setId('')}
        />
      )}
    </GraphContext.Provider>
  )
}
