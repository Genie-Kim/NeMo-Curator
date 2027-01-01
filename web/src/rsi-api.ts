import type { Draft, EditorJob } from './editor-api'
import { useEditorJob } from './editor-jobs'

type RsiInput = { draft: Draft; learn: number; test: number }
export type RsiPlan = {
  target: 'solve' | 'caption'
  full_search_max_calls: number
  max_calls: number
}

type Delta = { fixed: number; regressed: number; unresolved: number; total: number }
type Repair = 'before_check' | 'after_check' | 'normalize' | 'retry'
type Action = Repair | 'remove' | 'guidance' | 'stop'
type Candidate = Delta & {
  name: string
  placement: 'off' | Repair
  action: 'baseline' | Exclude<Action, 'stop'>
  reached: number
  applied: number
  reason: string
  score: number
  accepted: number
  calls: number
}
export type RsiResult = {
  outcome: 'validated' | 'no_dev_gain' | 'no_holdout_gain' | 'unchanged'
  decision?: { action: Action; reason: string }
  version: string | null
  calls_used: number
  candidate: string | null
  baseline_holdout?: number
  baseline_test?: Candidate
  candidate_holdout?: number
  trials: Candidate[]
  rule?: {
    when: 'target_blocked_before_rewrite' | 'regression' | 'quality_gain' | 'cost_gain' | 'no_gain'
    prefer: Action
    reason: string
  }
  test?: Candidate
}
type Job = EditorJob<RsiResult> & {
  version: string
  learn: number
  test: number
}

export function useRsi(url: string) {
  const session = useEditorJob<Job, RsiInput & { name: string }>(url, 'rsi')
  return {
    ...session,
    start: (input: RsiInput) => session.start({ ...input, name: 'rsi-' + Date.now() }),
  }
}
