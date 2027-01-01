import { useEffect, useState } from 'react'
import { api, enc } from './api'
import type { Draft, Trial } from './editor-api'

export type RsiInput = { draft: Draft; learn: number; test: number }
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
type Job = Pick<Trial, 'id' | 'state' | 'stage' | 'attempt' | 'version' | 'error'> & {
  name: string
  learn: number
  test: number
  result?: RsiResult
}

// Keep the job alive across dialog closes and keep its original draft for stale-result warnings.
export function useRsi(url: string) {
  const path = url + '/rsi'
  const [job, setJob] = useState<Job | null>()
  const [snapshot, remember] = useState<Draft>()
  const [pending, setPending] = useState(false)
  const [offline, setOffline] = useState(false)
  const [error, report] = useState('')
  const busy = job?.state === 'running' || job?.state === 'stopping'

  useEffect(() => {
    if (pending || offline || (job !== undefined && !busy)) return
    const controller = new AbortController()
    const timer = window.setTimeout(
      async () => {
        try {
          const next = await api<Job | null>(
            job ? path + '/' + enc(job.id) : path,
            undefined,
            controller.signal,
          )
          if (!controller.signal.aborted) {
            setJob(next)
            report('')
          }
        } catch (e) {
          if (!controller.signal.aborted) {
            report((e as Error).message)
            setJob(undefined)
            setOffline(true)
          }
        }
      },
      job ? 900 : 0,
    )
    return () => {
      controller.abort()
      clearTimeout(timer)
    }
  }, [job, busy, pending, path, offline])

  const submit = async (input?: RsiInput) => {
    if (pending || (input ? busy : !busy)) return false
    setPending(true)
    report('')
    try {
      if (input) {
        setJob(await api<Job>(path, { ...input, name: 'rsi-' + Date.now() }))
        remember(input.draft)
      } else if (job) {
        setJob(await api<Job>(path + '/' + enc(job.id) + '/stop', {}))
      }
      return true
    } catch (e) {
      report((e as Error).message)
      return false
    } finally {
      setPending(false)
    }
  }
  return {
    job,
    busy,
    snapshot,
    pending,
    error,
    offline,
    retry: () => setOffline(false),
    start: (input: RsiInput) => submit(input),
    stop: () => submit(),
  }
}
