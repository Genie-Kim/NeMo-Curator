import { useEffect, useState } from 'react'
import type { Rollout, RolloutResult } from './rollout'
import { registry } from './registry'

export type WorkflowNode = {
  id: string
  op: string
  x: number
  y: number
  prompt?: string | null
  model?: Model | null
}
export type Workflow = {
  nodes: WorkflowNode[]
  edges: { source: string; target: string }[]
}
export type BatchCuration = {
  engine: 'local' | 'nemo'
  batch_size: number
  min_input_chars: number
  max_input_chars?: number | null
  min_output_chars: number
  max_output_chars?: number | null
  dedup_input: 'exact' | 'whitespace'
  dedup_output: 'off' | 'context' | 'text'
  shard_rows: number
}
type CurationCounts = {
  input_filtered: number
  input_duplicates: number
  output_filtered: number
  output_duplicates: number
  exported: number
  shards: number
}
export type Config = {
  pipeline: {
    curation?: BatchCuration | null
    workflow?: Workflow | null
    rollouts?: Rollout[]
    node_models?: Record<string, Model>
    backend: string
    conditioning?: string
    quality_mode?: string
    blind_retry?: boolean
    workers: number
    sft: boolean
    profiles?: { name: string; language: string }[]
    captions: string[]
    candidates: number
    tolerance: number
  }
  teacher: Model
  judge: Model
}
export type Model = { model: string; temperature?: number; max_tokens?: number; effort?: string }
type Counts = {
  active: number
  pending: number
  accepted: number
  rejected: number
  failed: number
}
type MeterField = 'input_tokens' | 'output_tokens' | 'total_tokens' | 'cost_usd'
export type ModelCall = Record<MeterField, number | null> & {
  elapsed_ms: number
  failed: boolean
}
export type MeterTotals = Omit<ModelCall, 'failed'> & {
  calls: number
  errors: number
  reported: Record<MeterField, number>
}
type Usage =
  | { tracked: false }
  | {
      tracked: true
      partial_history: boolean
      totals: MeterTotals
      by_node: Record<string, MeterTotals>
      cost_per_accepted_usd: number | null
    }
export type Run = {
  name: string
  state: string
  phase?: string
  checks?: Record<string, number>
  workers: number
  version: string
  limit?: number
  profile?: string
  error?: string
  counts: Counts
  total: number
  owned: boolean
  stages: Record<string, number>
  rows: number
  jobs: Record<string, number>
  history: boolean
  usage?: Usage
  curation?: CurationCounts | null
  started_at?: number
  updated_at?: number
  backend?: string
  teacher?: string
  exports: string[]
  templates?: Record<string, string>
  config?: Config
  hash?: string
  recipe_hash?: string
}
export type Dataset = {
  name: string
  kind: string
  runs: Run[]
  config?: Config
  error?: string
  active: string
  backend_issue?: string
  versions: string[]
  unavailable?: string[]
}
export type Overview = { datasets: Dataset[]; read_only: boolean; demo: boolean }
export type Detail = Dataset & { run: Run | null; templates?: Record<string, string> }
type Activity = {
  id: number
  ts: number
  job_id: number | null
  stage: string
  attempt: number
  range_id?: string
  draw_index?: number
  calls?: ModelCall[]
  sample_id?: string
  kind?: string
}
export type Events = { items: Activity[]; next?: number }
export type Job = {
  id: number
  sample_id: string
  kind: string
  profile?: string
  question?: string
  preview?: string
  stage: string
  attempt: number
  updated_at?: number
  rejection?: string
}
export type Attempt = {
  attempt: number
  nodes?: {
    id: string
    candidate?: Attempt['candidate']
    review?: Attempt['review']
    condition_review?: Attempt['condition_review']
  }[]
  rejected_by?: string
  generation_mode?: string
  rejection?: string
  candidate?: {
    text?: string
    explanation?: string
    answer?: string
    evidence?: { image_index: number; fact: string }[]
  }
  review?: {
    visual: boolean
    logic: boolean
    coverage: boolean
    reason: string
    standalone?: boolean
    source_mention?: string
  }
  condition_review?: {
    reason: string
    checks: {
      condition_id: number
      visible: boolean
      covered: boolean
      position_matches: boolean
      quote: string
    }[]
  }
}
export type JobDetail = Job &
  RolloutResult & {
    images: boolean[]
    curation_reason?: 'output_length' | 'output_duplicate' | 'pending' | null
    attempts: Attempt[]
    error?: string
    training?: { text?: string; messages?: [{ content: { text?: string }[] }, { content: string }] }
  }
export const enc = encodeURIComponent
export const datasetUrl = (name: string) => '/api/datasets/' + enc(name)
export const runUrl = (dataset: string, run: string) => datasetUrl(dataset) + '/runs/' + enc(run)
export const pageUrl = (name: string, run = '', tab = 'flow') =>
  '#/dataset/' + enc(name) + '/' + tab + (run ? '/' + enc(run) : '')
export const busy = (run?: Run | null) =>
  !!run && ['starting', 'running', 'stopping'].includes(run.state)
export const done = (r: Run) => r.counts.accepted + r.counts.rejected + r.counts.failed
export const percent = (a: number, b: number) =>
  b ? parseFloat(((100 * a) / b).toFixed(1)) + '%' : '—'
export const num = (n: number) => n.toLocaleString('ko')
export const date = (s?: number, timeOnly = false) => {
  if (!s) return '—'
  const d = new Date(s),
    pad = (v: number) => String(v).padStart(2, '0')
  return (
    (timeOnly ? '' : `${pad(d.getMonth() + 1)}.${pad(d.getDate())} `) +
    `${pad(d.getHours())}:${pad(d.getMinutes())}` +
    (timeOnly ? ':' + pad(d.getSeconds()) : '')
  )
}
export const framework = (key?: string) =>
  ({
    openai: 'OpenAI 호환',
    codex: 'Codex CLI',
    curator: 'NeMo Curator',
    designer: 'Data Designer',
  })[key || ''] || '—'
const titles: Record<string, string> = {
  idle: '실행 전',
  starting: '준비 중',
  running: '생성 중',
  stopping: '중지 중',
  completed: '완료',
  stopped: '중지됨',
  error: '오류',
  started: '생성 시작',
  resumed: '생성 재개',
  loading: '이미지 로드',
  active: '처리 중',
  pending: '대기',
  accepted: '채택',
  rejected: '반려',
  failed: '실패',
  check: '규칙 검사',
  rollout: '롤아웃 시작',
  score_rollout: '롤아웃 채점',
  below_threshold: '최소 점수 미달',
  retry_solve: '풀이 재생성',
  retry_caption: '캡션 재생성',
  sft: 'SFT',
  dense: '상세 캡션',
  short: '짧은 캡션',
  comparative: '비교 캡션',
  mixed: '이전 혼합 데이터셋',
  unknown: '확인 필요',
  reference_leak: '정답·힌트 출처 노출',
  answer_mismatch: '정답 불일치',
  judge_rejected: '모델 검수 반려',
  not_standalone: '독립성 부족',
}
export const kindName = (k: string) => (k === 'caption' ? '캡션' : label(k))
export const label = (k: string) =>
  titles[k] ||
  registry.nodes[k]?.title ||
  k.replace(/^rewrite-/, '다듬기 ').replace(/^review-/, '추가 검수 ')
export async function api<T>(path: string, body?: unknown, signal?: AbortSignal): Promise<T> {
  const r = await fetch(path, {
    signal,
    ...(body
      ? {
          method: 'POST',
          headers: { 'X-Curator': '1', 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        }
      : {}),
  })
  if (!r.ok)
    throw new Error((await r.json().catch(() => null))?.error || `서버 응답 오류 (${r.status})`)
  return r.json()
}

export function useData<T>(path: string, period = 0, revision = 0) {
  const [state, set] = useState<{ path: string; data?: T; error?: string; time?: number }>({
    path: '',
  })
  useEffect(() => {
    if (!path) return
    const c = new AbortController()
    let timer: number
    async function load() {
      try {
        const data = await api<T>(path, undefined, c.signal)
        if (!c.signal.aborted) set({ path, data, time: Date.now() })
      } catch (e) {
        if (!c.signal.aborted)
          set((old) => ({ ...(old.path === path ? old : {}), path, error: (e as Error).message }))
      } finally {
        if (period && !c.signal.aborted)
          timer = window.setTimeout(load, document.hidden ? Math.max(period, 15000) : period)
      }
    }
    load()
    return () => {
      c.abort()
      clearTimeout(timer)
    }
  }, [path, period, revision])
  return state.path === path ? state : { path }
}
