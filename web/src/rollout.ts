import type { Workflow } from './api'
import { path, branches, branchName, has, type Branch } from './workflow'

export type Rubric = {
  kind: 'judge' | 'answer' | 'length'
  weight: number
  prompt?: string | null
  min_chars?: number | null
  max_chars?: number | null
}

export type Rollout = {
  input: string
  output: string
  count: number
  min_score: number
  rubrics: Rubric[]
}

export type RangeResult = Pick<Rollout, 'input' | 'output'> & {
  selected_rollout: number | null
  rollout_judge_calls: number
  rollouts: {
    index: number
    status: string
    score: number | null
    scores: (Pick<Rubric, 'kind' | 'weight'> & { index: number; score: number })[]
    text: string
    attempts: number
    rejection?: string
  }[]
}
export type RolloutResult = { rollout_ranges?: RangeResult[] }

export const rubricName = { judge: 'LLM Judge', answer: '정답 일치', length: '글자 수' }

// Port IDs refer to the first and last included nodes, in connection order.
export function segment(nodes: string[], spec: Rollout) {
  const start = nodes.indexOf(spec.input),
    end = nodes.indexOf(spec.output)
  return start >= 0 && end >= start ? nodes.slice(start, end + 1) : []
}

export function rangePath(graph: Workflow, spec: Rollout) {
  return branches.flatMap((b) => segment(path(graph, b), spec))
}

export function outputKind(graph: Workflow, output: string) {
  const node = graph.nodes.find((n) => n.id === output)
  if (!node) return null
  if (node.op === 'solve' || node.op === 'caption') return node.op
  if (node.op === 'rewrite') return path(graph, 'solve').includes(output) ? 'solve' : 'caption'
  return 'decision'
}

export function rolloutIssue(graph: Workflow, ranges: Rollout[] = []) {
  if (ranges.length > 2) return '롤아웃 구간은 두 개까지 추가할 수 있습니다.'
  const used = new Set<string>()
  for (const [i, spec] of ranges.entries()) {
    const section = '구간 ' + (i + 1)
    if (!spec.input || !spec.output) return section + '의 입력 포트와 출력 포트를 각각 선택하세요.'
    const steps = rangePath(graph, spec)
    if (!steps.length)
      return section + '의 포트를 확인하세요. 같은 경로의 노드를 연결 순서대로 선택하세요.'
    if (steps.some((id) => used.has(id)))
      return '두 롤아웃 구간이 겹칩니다. 각 노드를 한 구간에만 포함하세요.'
    steps.forEach((id) => used.add(id))
    const target = outputKind(graph, spec.output)
    for (const [index, r] of spec.rubrics.entries()) {
      const title = section + ' · 루브릭 ' + (index + 1)
      if (target === 'decision' && r.kind !== 'judge')
        return title + '에서 검수 결과를 평가하려면 LLM Judge를 선택하세요.'
      if (target !== 'solve' && r.kind === 'answer')
        return title + '의 정답 일치는 풀이 텍스트에만 적용할 수 있습니다.'
      if (r.kind === 'judge' && !r.prompt?.trim()) return title + '에 채점 기준을 입력하세요.'
      if (r.kind === 'length') {
        if (r.min_chars == null && r.max_chars == null)
          return title + '에 최소 또는 최대 글자 수를 입력하세요.'
        if (r.min_chars != null && r.max_chars != null && r.min_chars > r.max_chars)
          return title + '의 최대 글자 수가 최소 글자 수보다 작습니다.'
      }
    }
  }
  return ''
}

export const forBranch = (graph: Workflow, branch: Branch, ranges: Rollout[] = []) =>
  ranges.filter((r) => segment(path(graph, branch), r).length > 0)

const modelNodes = (nodes: string[]) => nodes.filter((id) => !id.startsWith('check-')).length

// Outside ranges each step runs once. Ranges are disjoint, so their costs add.
export function maxCalls(nodes: string[], attempts: number, ranges: Rollout[] = []) {
  const active = ranges.filter((spec) => segment(nodes, spec).length)
  if (!active.length) return modelNodes(nodes) * attempts
  return active.reduce((calls, spec) => {
    const judges = spec.rubrics.filter((r) => r.kind === 'judge').length
    return calls + modelNodes(segment(nodes, spec)) * (spec.count - 1) + judges * spec.count
  }, modelNodes(nodes))
}

export function costHint(graph: Workflow, attempts: number, ranges: Rollout[]) {
  if (ranges.some((r) => !Number.isInteger(r.count) || r.count < 1 || r.count > 64)) return ''
  const estimates = branches
    .filter((b) => has(graph, b))
    .map(
      (b) =>
        branchName(b) +
        ' ' +
        maxCalls(path(graph, b), attempts, ranges).toLocaleString('ko') +
        '회',
    )
  return '작업 한 건당 최대 모델 호출 · ' + estimates.join(' · ')
}
export type RangeMarker = { index: number; count: number; input: boolean; output: boolean }
export function rangeMarkers(graph: Workflow, ranges: Rollout[] = []) {
  const markers = new Map<string, RangeMarker>()
  ranges.forEach((spec, i) => {
    for (const id of rangePath(graph, spec)) {
      markers.set(id, {
        index: i + 1,
        count: spec.count,
        input: id === spec.input,
        output: id === spec.output,
      })
    }
  })
  return markers
}
