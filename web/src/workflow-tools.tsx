import { createContext, useContext, useState } from 'react'
import {
  ArrowLeft,
  ArrowRight,
  ArrowUp,
  ArrowDown,
  Undo2,
  Redo2,
  RotateCcw,
  Plus,
  Trash2,
  LayoutPanelLeft,
  WandSparkles,
  ScanSearch,
  ListChecks,
  Unplug,
  PencilLine,
  type LucideIcon,
} from 'lucide-react'
import type { Workflow } from './api'
import { Dialog, Select } from './ui'
import {
  arrange,
  branchName,
  branches,
  disconnect,
  has,
  insert,
  isBranch,
  maxNodes,
  path,
  remove,
  stageTitle,
  swap,
  type Branch,
  type Wire,
} from './workflow'

export function useGraphEdit(
  graph: Workflow,
  defaults: Workflow | undefined,
  update: ((next: Workflow) => void) | undefined,
  visible: Branch,
  reveal: (branch: Branch) => void,
) {
  const [past, setPast] = useState<Workflow[]>([])
  const [future, setFuture] = useState<Workflow[]>([])
  const [palette, show] = useState<{ wire?: Wire }>()
  if (!defaults || !update) return null
  const change = (next: Workflow) => {
    if (next === graph || JSON.stringify(next) === JSON.stringify(graph)) return
    setPast([...past.slice(-49), graph])
    setFuture([])
    update(next)
  }
  // Layout undo should not revert a prompt edited in the separate settings panel.
  function restore(snapshot: Workflow) {
    return {
      ...snapshot,
      nodes: snapshot.nodes.map((n) => {
        const current = graph.nodes.find((m) => m.id === n.id)
        return current ? { ...current, x: n.x, y: n.y } : n
      }),
    }
  }
  const toolbar = (
    <div className="actions graph-tools">
      <button className="small graph-add" onClick={() => show({})}>
        <Plus size={16} />
        노드 추가
      </button>
      <button className="small" onClick={() => change(arrange(graph))}>
        <LayoutPanelLeft size={15} />
        자동 정렬
      </button>
      <button
        className="bare"
        aria-label="실행 취소"
        title="실행 취소"
        disabled={!past.length}
        onClick={() => {
          setPast(past.slice(0, -1))
          setFuture([...future, graph])
          update(restore(past[past.length - 1]))
        }}
      >
        <Undo2 />
      </button>
      <button
        className="bare"
        aria-label="다시 실행"
        title="다시 실행"
        disabled={!future.length}
        onClick={() => {
          setPast([...past, graph])
          setFuture(future.slice(0, -1))
          update(restore(future[future.length - 1]))
        }}
      >
        <Redo2 />
      </button>
      <button
        className="bare"
        aria-label="기본 구성 복원"
        title="기본 구성 복원"
        onClick={() => change(defaults)}
      >
        <RotateCcw />
      </button>
    </div>
  )
  return {
    graph,
    change,
    toolbar,
    open: (wire: Wire) => show({ wire }),
    dialog: palette && (
      <Palette
        graph={graph}
        defaults={defaults}
        visible={visible}
        wire={palette.wire}
        close={() => show(undefined)}
        change={(next, branch) => {
          change(next)
          if (branch) reveal(branch)
          show(undefined)
        }}
      />
    ),
  }
}

export const GraphContext = createContext<ReturnType<typeof useGraphEdit>>(null)

export function NodeTools({ id, mobile = false }: { id: string; mobile?: boolean }) {
  const edit = useContext(GraphContext)
  if (!edit || id === 'loading' || id === 'exporting') return null
  const { graph, change } = edit
  const previous = graph.edges.find((e) => e.target === id)?.source
  const next = graph.edges.find((e) => e.source === id)?.target
  const canSwap = (other?: string) =>
    !!other && !isBranch(other) && other !== 'loading' && other !== 'exporting'
  const title = stageTitle(id)
  const Earlier = mobile ? ArrowUp : ArrowLeft,
    Later = mobile ? ArrowDown : ArrowRight
  return (
    <div
      className="node-tools nodrag nopan"
      onClick={(e) => e.stopPropagation()}
      onKeyDown={(e) => e.stopPropagation()}
    >
      {!isBranch(id) && (
        <>
          <button
            className="bare"
            disabled={!canSwap(previous)}
            aria-label={title + ' 앞으로 이동'}
            title="앞으로 이동"
            onClick={() => change(swap(graph, id, previous!))}
          >
            <Earlier />
          </button>
          <button
            className="bare"
            disabled={!canSwap(next)}
            aria-label={title + ' 뒤로 이동'}
            title="뒤로 이동"
            onClick={() => change(swap(graph, id, next!))}
          >
            <Later />
          </button>
        </>
      )}
      <button
        className="bare remove-node"
        aria-label={title + ' 삭제'}
        title={isBranch(id) ? '생성 경로 삭제' : '노드 삭제'}
        onClick={() => {
          if (
            isBranch(id) &&
            !window.confirm(`${branchName(id)}의 노드 ${path(graph, id).length}개를 삭제할까요?`)
          )
            return
          change(remove(graph, id))
        }}
      >
        <Trash2 />
      </button>
    </div>
  )
}

function Palette({
  graph,
  defaults,
  visible,
  wire,
  change,
  close,
}: {
  graph: Workflow
  defaults: Workflow
  visible: Branch
  wire?: Wire
  change: (next: Workflow, branch?: Branch) => void
  close: () => void
}) {
  const available = branches.filter((id) => has(defaults, id))
  const branchFor = (id: Branch) => (wire ? path(graph, id).includes(wire.source) : has(graph, id))
  const [branch, setBranch] = useState((wire ? available.find(branchFor) : visible) || available[0])
  const [after, setAfter] = useState(wire?.source ?? branch)
  const route = path(graph, branch)
  const stock = path(defaults, branch).slice(1)
  const full = graph.nodes.length >= maxNodes
  const add = (op: string, title: string, Icon: LucideIcon, hint: string) => (
    <button
      key={op}
      className="palette-item"
      aria-label={title + ' 추가'}
      disabled={full || has(graph, op)}
      onClick={() => change(insert(graph, op, after), branch)}
    >
      <span>
        <Icon size={19} />
      </span>
      <div>
        <b>{title}</b>
        <small>{hint}</small>
      </div>
      {has(graph, op) ? <small>사용 중</small> : <Plus size={16} />}
    </button>
  )
  const allowed = !wire || (wire.source !== 'loading' && available.some(branchFor))
  return (
    <Dialog title={wire ? '연결 편집' : '노드 추가'} close={close} className="graph-palette">
      {wire ? (
        <div className="between wire-header">
          <b>
            {stageTitle(wire.source)} → {stageTitle(wire.target)}
          </b>
          <button className="small" onClick={() => change(disconnect(graph, wire))}>
            <Unplug size={15} />
            연결 끊기
          </button>
        </div>
      ) : (
        available.length > 1 && (
          <div className="switch">
            {available.map((id) => (
              <button
                key={id}
                className={id === branch ? 'selected' : ''}
                onClick={() => {
                  setBranch(id)
                  setAfter(id)
                }}
              >
                {branchName(id)}
              </button>
            ))}
          </div>
        )
      )}
      {full && <p className="red">노드는 최대 {maxNodes}개까지 추가할 수 있습니다.</p>}
      {!allowed ? (
        <p className="muted">생성 노드와 결과 저장 사이에 노드를 추가할 수 있습니다.</p>
      ) : route.length === 0 ? (
        <>
          <p className="muted">생성 노드를 추가한 뒤 필요한 검수 노드를 선택하세요.</p>
          {add(
            branch,
            stageTitle(branch),
            PencilLine,
            branchName(branch) + '를 입력과 결과 저장 사이에 추가합니다.',
          )}
        </>
      ) : (
        <>
          {!wire && (
            <label>
              삽입 위치
              <Select
                aria-label="삽입 위치"
                value={after}
                onChange={(e) => setAfter(e.target.value)}
              >
                {route.map((id) => (
                  <option key={id} value={id}>
                    {stageTitle(id)} 다음
                  </option>
                ))}
                <option value="">직접 연결</option>
              </Select>
            </label>
          )}
          <div className="palette-grid">
            {add('rewrite', '다듬기', WandSparkles, '이미지를 보고 문장을 다시 씁니다.')}
            {add('review', '추가 검수', ScanSearch, '직접 정한 기준으로 평가합니다.')}
            {stock.map((id) =>
              add(
                id,
                stageTitle(id),
                id.startsWith('check-') ? ListChecks : ScanSearch,
                id.startsWith('check-')
                  ? '형식과 길이 등을 검사합니다.'
                  : id === 'judge_conditions'
                    ? '필수 사실과 위치를 대조합니다.'
                    : '이미지와 생성 결과를 대조합니다.',
              ),
            )}
          </div>
        </>
      )}
    </Dialog>
  )
}
