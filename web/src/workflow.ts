import { label, type Workflow, type WorkflowNode } from './api'

export type Wire = Workflow['edges'][number]
export const branches = ['solve', 'caption'] as const
export type Branch = (typeof branches)[number]
export const isBranch = (id: string): id is Branch => id === 'solve' || id === 'caption'
export const branchName = (id: Branch) => (id === 'solve' ? '풀이 경로' : '캡션 경로')
export const has = (graph: Workflow, id: string) => graph.nodes.some((n) => n.id === id)
export const stageTitle = (id: string) =>
  id === 'loading' ? '입력 데이터' : id.startsWith('check-') ? '규칙 검사' : label(id)
export const maxNodes = 32

// Follow links, never screen coordinates or the order of the API's node array.
// A draft may have dangling ends while its ports are being rewired.
export function path(graph: Workflow, start: string): string[] {
  const ids: string[] = []
  let id: string | undefined = start
  while (id && id !== 'exporting' && has(graph, id) && !ids.includes(id)) {
    ids.push(id)
    id = graph.edges.find((e) => e.source === id)?.target
  }
  return ids
}

function branchOf(id: string) {
  if (['solve', 'check-solve', 'judge_solution'].includes(id)) return 'solve'
  if (['caption', 'check-caption', 'judge_caption', 'judge_conditions'].includes(id))
    return 'caption'
}

export function workflowError(graph: Workflow) {
  if (graph.nodes.length > maxNodes) return `노드는 최대 ${maxNodes}개까지 추가할 수 있습니다.`
  const ids = new Set(graph.nodes.map((n) => n.id))
  if (ids.size !== graph.nodes.length) return '노드 ID가 중복되었습니다.'
  if (!ids.has('loading') || !ids.has('exporting'))
    return '입력 데이터와 결과 저장 노드가 필요합니다.'
  if (!branches.some((id) => ids.has(id))) return '노드 추가에서 생성 경로를 하나 이상 추가하세요.'
  for (const { source, target } of graph.edges) {
    if (!ids.has(source) || !ids.has(target)) return '삭제된 노드와 연결된 선이 있습니다.'
    if (source === 'exporting' || target === 'loading' || source === target)
      return '연결 방향을 확인하세요.'
    if ((source === 'loading') !== isBranch(target))
      return '입력 데이터는 풀이 생성 또는 캡션 생성에 직접 연결하세요.'
  }
  for (const { id, op, prompt } of graph.nodes) {
    if ((op === 'review' || op === 'rewrite') && (!prompt?.trim() || prompt.trim().length > 16000))
      return `${stageTitle(id)} 지시문은 1~16,000자로 입력하세요.`
    if (id === 'loading' || id === 'exporting') continue
    const input = graph.edges.filter((e) => e.target === id)
    const output = graph.edges.filter((e) => e.source === id)
    if (input.length !== 1 || output.length !== 1)
      return `${stageTitle(id)} 노드의 ${input.length !== 1 ? '왼쪽 입력' : '오른쪽 출력'}을 한 곳에 연결하세요.`
  }
  const visited = new Set(['loading', 'exporting'])
  for (const branch of branches) {
    for (const id of path(graph, branch)) {
      if (branchOf(id) && branchOf(id) !== branch)
        return `${stageTitle(id)} 노드의 생성 경로가 맞지 않습니다.`
      visited.add(id)
    }
  }
  return visited.size === ids.size ? '' : '순환 연결을 끊고 모든 노드를 생성 경로에 연결하세요.'
}

const same = (a: Wire, b: Wire) => a.source === b.source && a.target === b.target
export const disconnect = (graph: Workflow, wire: Wire): Workflow => ({
  ...graph,
  edges: graph.edges.filter((e) => !same(e, wire)),
})

// Occupied ports are replaced like a patch cable. A missing link is a valid
// editing state, so the user can rewire a path in several gestures.
export function connect(graph: Workflow, { source, target }: Wire, previous?: Wire) {
  const rest = previous ? disconnect(graph, previous) : graph
  if (rest.edges.some((e) => same(e, { source, target }))) return graph
  if (
    source === 'exporting' ||
    target === 'loading' ||
    source === target ||
    (source === 'loading') !== isBranch(target)
  )
    return null
  const edges = rest.edges.filter(
    (e) =>
      (source === 'loading' || e.source !== source) &&
      (target === 'exporting' || e.target !== target),
  )
  if (path({ ...graph, edges }, target).includes(source)) return null
  return { ...graph, edges: [...edges, { source, target }] }
}

export function arrange(graph: Workflow): Workflow {
  const routes = branches.map((branch) => path(graph, branch)).filter((p) => p.length)
  const positions = new Map<string, { x: number; y: number }>()
  positions.set('loading', { x: 0, y: 0 })
  routes.forEach((route, i) =>
    route.forEach((id, j) =>
      positions.set(id, { x: 230 * (j + 1), y: routes.length > 1 ? (i ? 110 : -110) : 0 }),
    ),
  )
  positions.set('exporting', { x: 230 * (1 + Math.max(0, ...routes.map((r) => r.length))), y: 0 })
  // Detached components stay visible below the connected paths.
  let index = 0
  return {
    ...graph,
    nodes: graph.nodes.map((n) => ({
      ...n,
      ...(positions.get(n.id) || { x: 230 * index++, y: 330 }),
    })),
  }
}

export function remove(graph: Workflow, id: string): Workflow {
  const drop = isBranch(id) ? path(graph, id) : [id]
  const prev = graph.edges.find((e) => e.target === id)?.source
  const next = graph.edges.find((e) => e.source === id)?.target
  const edges = graph.edges.filter((e) => !drop.includes(e.source) && !drop.includes(e.target))
  if (!isBranch(id) && prev && next) edges.push({ source: prev, target: next })
  return { nodes: graph.nodes.filter((n) => !drop.includes(n.id)), edges }
}

export function swap(graph: Workflow, a: string, b: string): Workflow {
  const other = (id: string) => (id === a ? b : id === b ? a : id)
  return {
    nodes: graph.nodes.map((n) => {
      if (n.id !== a && n.id !== b) return n
      const { x, y } = graph.nodes.find((m) => m.id === other(n.id))!
      return { ...n, x, y }
    }),
    edges: graph.edges.map(({ source, target }) => ({
      source: other(source),
      target: other(target),
    })),
  }
}

const instructions: Record<string, string> = {
  rewrite:
    'Preserve the meaning and correct details. Improve clarity and natural phrasing, checking all visual claims against the images. Keep the original language and format.',
  review:
    'Check that every factual statement is supported by the images and the task. Reject unsupported details, inconsistencies and references to hidden instructions.',
}

export function insert(graph: Workflow, op: string, after: string): Workflow {
  let id = op
  const prompt = instructions[op]
  if (prompt) {
    let i = 1
    while (has(graph, op + '-' + i)) i++
    id = op + '-' + i
  }
  const node: WorkflowNode = { id, op, x: 0, y: 0, ...(prompt && { prompt }) }
  const nodes = [...graph.nodes, node]
  if (isBranch(id))
    return arrange({
      nodes,
      edges: [
        ...graph.edges,
        { source: 'loading', target: id },
        { source: id, target: 'exporting' },
      ],
    })
  if (!after) return arrange({ nodes, edges: graph.edges })
  const next = graph.edges.find((e) => e.source === after)?.target
  const edges = graph.edges.filter((e) => e.source !== after)
  edges.push({ source: after, target: id })
  if (next) edges.push({ source: id, target: next })
  return arrange({ nodes, edges })
}
