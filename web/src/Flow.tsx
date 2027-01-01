import { Fragment, useState, useMemo, useCallback, useEffect } from 'react'
import {
  ReactFlow,
  Handle,
  Position,
  Background,
  Controls,
  useNodesState,
  type Node,
  type NodeProps,
  type Edge,
  type ReactFlowInstance,
} from '@xyflow/react'
import {
  ArrowDown,
  ChevronRight,
  ClipboardCheck,
  ScanSearch,
  FileOutput,
  Image,
  Database,
  Sparkles,
  ListChecks,
  FileText,
  Code2,
  Maximize2,
  X,
  Settings2,
  PencilLine,
  type LucideIcon,
} from 'lucide-react'
import { type Config, type Run, type Model, label, num, framework } from './api'
import { Dialog, CopyText, Notice } from './ui'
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
  left: boolean
  right: boolean
}
type Card = Node<{ step: Step; count: number; changed?: boolean }, 'step'>
function StepCard({ data, selected }: NodeProps<Card>) {
  const { step: s, count } = data
  return (
    <div className={`node ${s.group} ${selected ? 'chosen' : ''} ${count ? 'active-node' : ''}`}>
      {s.left && <Handle type="target" position={Position.Left} />}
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
      {s.right && <Handle type="source" position={Position.Right} />}
    </div>
  )
}
const nodeTypes = { step: StepCard }
function recipe(config: Config, run?: Run | null) {
  const p = config.pipeline,
    ref = p.conditioning === 'reference',
    caption = p.captions.length > 0
  const steps: Card[] = [],
    edges: Edge[] = []
  const add = (
    stage: string,
    group: string,
    icon: LucideIcon,
    title: string,
    hint: string,
    role: string,
    explanation: string,
    x: number,
    y: number,
    prev: string[],
    model?: Model,
    retry?: string,
  ) => {
    const id = stage === 'check' ? 'check-' + prev[0] : stage
    const step = {
      id,
      stage,
      group,
      icon,
      title,
      hint,
      role,
      explanation,
      model,
      retry,
      left: !!prev.length,
      right: id !== 'exporting',
    }
    const count =
      (stage === 'check' && mixed ? run?.checks?.[id] || 0 : run?.stages[stage] || 0) +
      (retry ? run?.stages[retry] || 0 : 0)
    steps.push({
      id,
      type: 'step',
      data: { step, count },
      position: { x: x * 214, y },
      ariaLabel: title,
      selectable: true,
    })
    prev.forEach((source) =>
      edges.push({
        id: source + ':' + id,
        source,
        target: id,
        animated: count > 0,
        style: { stroke: count ? 'var(--primary)' : 'var(--edge)', strokeWidth: 2.2 },
      }),
    )
    return id
  }
  const mixed = p.sft && caption,
    ends: string[] = []
  const first = add(
    'loading',
    'input',
    Database,
    '입력 데이터',
    run?.rows ? num(run.rows) + '개 샘플' : 'train.jsonl',
    'Input',
    '입력 검증과 중복 제거 후 작업마다 이미지 1~2장을 읽습니다. 같은 샘플에서도 풀이, 캡션, 프로필에 따라 여러 작업이 생길 수 있습니다.',
    0,
    0,
    [],
  )
  for (const qa of [true, false]) {
    if (qa ? !p.sft : !caption) continue
    const op = qa ? 'solve' : 'caption',
      judge = qa ? 'judge_solution' : 'judge_caption',
      teacherModel = p.node_models?.[op] || config.teacher,
      judgeModel = p.node_models?.[judge] || config.judge,
      conditionsModel = p.node_models?.judge_conditions || config.judge,
      y = mixed ? (qa ? -109 : 109) : 0
    const generate = add(
      op,
      qa ? 'solve' : 'caption',
      qa ? Sparkles : Image,
      label(op),
      teacherModel.model,
      'Teacher',
      ref
        ? qa
          ? '정답과 힌트를 참고해 이미지와 질문만으로 이해할 수 있는 풀이를 생성합니다.'
          : '필수 사실과 위치 조건을 참고해 이미지에 근거한 캡션을 생성합니다.'
        : '비공개 참조를 제공하지 않고 이미지를 바탕으로 생성합니다.',
      1,
      y,
      [first],
      teacherModel,
      p.blind_retry ? 'retry_' + op : undefined,
    )
    const check = add(
      'check',
      'local',
      ListChecks,
      '규칙 검사',
      qa ? '정답 · 근거 · 형식' : '빈 캡션 · 형식',
      'Local',
      (qa
        ? '정답과 별칭을 대조하고 이미지별 근거를 확인합니다. 허용 오차는 ' +
          p.tolerance +
          '입니다.'
        : '비어 있는 문장과 숨은 추론 태그를 검사합니다.') +
        (ref ? ' 참조 정보의 출처를 노출한 후보를 걸러냅니다.' : '') +
        ' 프로필이 있다면 길이와 언어, 필수 용어도 검사합니다.',
      2,
      y,
      [generate],
    )
    const inspect = add(
      judge,
      'judge',
      ScanSearch,
      label(judge),
      judgeModel.model,
      'Judge',
      '정답과 힌트를 숨긴 상태에서 이미지와 생성 후보를 대조합니다. 시각적 근거, 논리와 질문 충족 여부를 확인합니다.' +
        (ref ? ' 독립적인 서술인지, 주어진 조건을 언급했는지도 검사합니다.' : ''),
      3,
      y,
      [check],
      judgeModel,
    )
    ends.push(
      !qa && ref
        ? add(
            'judge_conditions',
            'judge',
            ClipboardCheck,
            '조건 검수',
            conditionsModel.model,
            'Judge',
            '캡션에 들어가야 할 사실이 이미지와 일치하는지, 위치와 필수 내용이 정확한지 따로 확인합니다.',
            4,
            y,
            [inspect],
            conditionsModel,
          )
        : inspect,
    )
  }
  add(
    'exporting',
    'output',
    FileOutput,
    '결과 저장',
    run?.total ? num(run.counts.accepted) + '건 채택' : 'JSONL',
    'Output',
    '검수를 통과한 풀이와 캡션을 각각 sft.jsonl, pretrain.jsonl에 저장합니다. 시도별 후보와 검수 결과는 audit.jsonl에 따로 기록합니다.',
    caption && ref ? 5 : 4,
    0,
    ends,
  )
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
  const prompt = templates[op]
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
            <span>프롬프트 버전</span>
            <b>
              {run.version} · {run.hash.slice(0, 10)}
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
            {run?.hash ? '실행 시 저장한 템플릿' : '활성 템플릿'} · {op}.txt
          </small>
          <pre className="prompt">
            {prompt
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
export function Flow({
  config,
  templates,
  run,
  edit,
  select,
  changed,
}: {
  config: Config
  templates: Record<string, string>
  run: Run | null
  edit?: (id: string) => void
  select?: (id: string) => void
  changed?: Set<string>
}) {
  const [large, setLarge] = useState(false)
  const [branch, setBranch] = useState('solve')
  const [id, setId] = useState('')
  const pick = (node: string) => (select && node !== 'exporting' ? select(node) : setId(node))
  const { steps, edges } = useMemo(() => {
    const graph = recipe(config, run)
    for (const node of graph.steps) node.data.changed = changed?.has(node.id)
    return graph
  }, [config, run, changed])
  const [nodes, setNodes, change] = useNodesState<Card>(steps)
  const [editor, setEditor] = useState<ReactFlowInstance<Card, Edge>>()
  const init = useCallback((i: ReactFlowInstance<Card, Edge>) => setEditor(i), [])
  useEffect(() => {
    setNodes((old) =>
      steps.map((s) => {
        const prev = old.find((n) => s.id === n.id)
        return prev ? { ...prev, data: s.data } : s
      }),
    )
  }, [steps, setNodes])
  useEffect(() => {
    if (!editor) return
    const resize = () => editor.fitView({ padding: 0.065, maxZoom: 1.2 })
    const timer = window.setTimeout(resize, 80)
    const escape = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && !document.querySelector('dialog[open]')) setLarge(false)
    }
    window.addEventListener('resize', resize)
    window.addEventListener('keydown', escape)
    return () => {
      clearTimeout(timer)
      window.removeEventListener('resize', resize)
      window.removeEventListener('keydown', escape)
    }
  }, [editor, large, steps.length])
  const mixed = config.pipeline.sft && config.pipeline.captions.length > 0
  const vertical = mixed
    ? steps.filter((s) => !s.position.y || s.position.y < 0 === (branch === 'solve'))
    : steps
  const step = steps.find((x) => x.id === id)?.data.step
  return (
    <>
      <section className={`panel flow ${large ? 'fullscreen' : ''}`}>
        <div className="between flow-title">
          <div className="actions">
            <Code2 size={18} />
            <b>{framework(config.pipeline.backend)}</b>
            <i />
            <span>
              {config.pipeline.conditioning === 'reference' ? '조건부 생성' : '블라인드 생성'}
            </span>
            <i />
            <span>최대 {config.pipeline.candidates}회 시도</span>
          </div>
          <div className="actions flow-actions">
            {edit && (
              <button className="small" onClick={() => edit('')}>
                <PencilLine size={15} />
                파이프라인 편집
              </button>
            )}
            <button
              className="bare"
              aria-label={large ? '전체 화면 닫기' : '전체 화면'}
              onClick={() => setLarge(!large)}
            >
              {large ? <X /> : <Maximize2 />}
            </button>
          </div>
        </div>
        <div className="compact-steps">
          {mixed && (
            <div className="switch">
              {['solve', 'caption'].map((k) => (
                <button
                  key={k}
                  className={k === branch ? 'selected' : ''}
                  onClick={() => setBranch(k)}
                >
                  {k === 'solve' ? '풀이 경로' : '캡션 경로'}
                </button>
              ))}
            </div>
          )}
          {vertical.map(({ data: { step: s, count } }, i) => (
            <Fragment key={s.id}>
              {i > 0 && <ArrowDown size={20} />}
              <button className={'node compact-step ' + s.group} onClick={() => pick(s.id)}>
                <span>
                  <s.icon size={18} />
                </span>
                <div className="node-top">
                  <b>{s.title}</b>
                  <small>
                    {s.role} · {s.hint}
                  </small>
                </div>
                {count > 0 && <em>{count}건 처리 중</em>}
                {changed?.has(s.id) && <em>수정됨</em>}
                <ChevronRight size={15} />
              </button>
            </Fragment>
          ))}
        </div>
        <div className="canvas">
          <ReactFlow<Card>
            nodes={nodes}
            edges={edges}
            onNodesChange={change}
            nodeTypes={nodeTypes}
            nodesConnectable={false}
            edgesFocusable={false}
            deleteKeyCode={null}
            nodesDraggable
            fitView
            fitViewOptions={{ padding: 0.065, maxZoom: 1.2 }}
            minZoom={0.32}
            maxZoom={2}
            onInit={init}
            onNodeClick={(_, n) => pick(n.id)}
            onKeyDown={(e) => {
              const n = (e.target as HTMLElement).closest('.react-flow__node')
              if (n && (e.key === 'Enter' || e.key === ' ')) pick(n.getAttribute('data-id') || '')
            }}
            zoomOnScroll={false}
            panOnScroll={false}
            preventScrolling={false}
          >
            <Background gap={19} size={1.2} color="var(--dots)" />
            <Controls showInteractive={false} fitViewOptions={{ padding: 0.065, maxZoom: 1.2 }} />
          </ReactFlow>
        </div>
        <div className="panel-foot">
          <span>
            <FileText size={15} />
            {select
              ? '노드를 선택해 수정하세요. 점이 표시된 노드는 변경된 설정을 사용합니다.'
              : '노드를 선택하면 단계 설정과 프롬프트를 볼 수 있습니다.'}
          </span>
        </div>
      </section>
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
    </>
  )
}
