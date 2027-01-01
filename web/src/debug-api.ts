import { useEffect, useMemo, useState } from 'react'
import { api } from './api'
import type { Choice, Draft, TrialInput } from './editor-api'
import { path } from './workflow'
import type { RolloutResult } from './rollout'

export type Mode = 'node' | 'from' | 'to' | 'all'
type Selection = Pick<TrialInput, 'run' | 'job_id' | 'sample_id' | 'profile'>
export type Candidate = { answer?: string; explanation?: string; text?: string }
export type Output = Candidate & {
  visual?: boolean
  logic?: boolean
  coverage?: boolean
  standalone?: boolean
  passed?: boolean
  checks?: { condition_id: number; visible: boolean; covered: boolean; position_matches: boolean }[]
}
export type Step = {
  id: string
  attempt: number
  model?: string
  elapsed_ms?: number
  rejection?: string
  error?: string
  prompt?: string
  usage?: {
    input_tokens?: number
    output_tokens?: number
    total_tokens?: number
    cost_usd?: number
  }
  input: Candidate | null
  output: Output | null
}
export type Inspect = {
  kind: string
  question: string | null
  images: boolean[]
  nodes: string[]
  node: string
  source: 'trial' | 'checkpoint' | null
  cache: string | null
  ready: boolean
  issue?: string
  input: Candidate | null
  before: Step | null
}
export type DebugResult = Inspect &
  RolloutResult & {
    mode: Mode
    steps: Step[]
    after: Step | null
    status: string
    calls: number
    elapsed_ms: number
  }
type Status = {
  id: string
  state: 'running' | 'stopping' | 'completed' | 'error' | 'stopped'
  stage: string
  attempt: number
  error?: string
  result?: DebugResult
}
const processing = (s?: Status) => s?.state === 'running' || s?.state === 'stopping'
const message = (e: unknown) => (e as Error).message

// Keep IDs in the editor so closing a dialog or editing a prompt doesn't
// unpin the node. Only the server owns the pinned inputs and cached outputs.
export function useDebug(url: string, draft: Draft, active: boolean) {
  const root = url + '/debug'
  const [sample, setSample] = useState<Selection>()
  const [picking, choose] = useState(true)
  const [node, setNode] = useState('')
  const [mode, setMode] = useState<Mode>('all')
  const [pin, setPin] = useState<string | null>(null)
  const [requesting, pending] = useState(false)
  const [status, setStatus] = useState<Status>()
  const [stamp, snapshot] = useState<Draft>()
  const [error, report] = useState('')
  const [inspection, setInspection] = useState<{
    request: unknown
    data?: Inspect
    error?: string
  }>()
  const running = processing(status)
  const busy = running || requesting
  const graph = draft.settings.pipeline.workflow!
  const request = useMemo(
    () =>
      active && !picking && sample && !running
        ? { draft, ...sample, node, cache: pin, pinned: !!pin }
        : null,
    [active, picking, sample, running, node, pin, draft, status?.result],
  )
  const info = inspection?.request === request ? inspection?.data : undefined
  const inspectError = inspection?.request === request ? inspection?.error : undefined

  useEffect(() => {
    if (!request) return
    const controller = new AbortController()
    api<Inspect>(root + '/inspect', request, controller.signal)
      .then((data) => {
        if (!controller.signal.aborted) setInspection({ request, data })
      })
      .catch((e) => {
        if (!controller.signal.aborted) setInspection({ request, error: message(e) })
      })
    return () => controller.abort()
  }, [root, request])

  useEffect(() => {
    if (!status || !running || requesting) return
    const controller = new AbortController()
    const timer = window.setTimeout(async () => {
      try {
        const update = await api<Status>(root + '/' + status.id, undefined, controller.signal)
        if (!controller.signal.aborted) {
          setStatus(update)
          report('')
        }
      } catch (e) {
        if (!controller.signal.aborted) {
          report(message(e))
          setStatus(undefined)
        }
      }
    }, 750)
    return () => {
      controller.abort()
      window.clearTimeout(timer)
    }
  }, [root, status, running, requesting])

  function unpin() {
    setPin(null)
    setSample((current) => current && { ...current })
    setStatus(undefined)
    report('')
  }
  function target(next: string) {
    setNode(next)
    unpin()
  }
  function open(id: string) {
    if (busy || pin) return
    if (id && id !== node) {
      const branch = path(graph, 'solve').includes(id) ? 'solve' : 'caption'
      if (!sample || !path(graph, branch).includes(node)) choose(true)
      target(id)
      setMode('node')
    } else if (!node || !graph.nodes.some((n) => n.id === node)) {
      target('')
      setMode('all')
      choose(true)
    }
  }
  function selectSample({ job_id, profile, run, sample_id }: TrialInput, choice: Choice) {
    const nodes = path(graph, choice.kind === 'sft' ? 'solve' : 'caption')
    setSample({ job_id, profile, run, sample_id })
    target(nodes.includes(node) ? node : nodes[0])
    choose(false)
  }

  async function submit(action: 'run' | 'pin' | 'stop') {
    if (requesting) return
    pending(true)
    report('')
    try {
      if (action === 'stop') {
        if (status) setStatus(await api<Status>(root + '/' + status.id + '/stop', {}))
        return
      }
      if (!info || !request || running) return
      const input = { ...request, node: info.node, cache: info.cache }
      if (action === 'pin') {
        const fixed = await api<Inspect>(root + '/pin', input)
        setPin(fixed.cache)
        setNode(fixed.node)
        if (mode === 'to' || mode === 'all') setMode('node')
        setStatus(undefined)
      } else {
        const next = await api<Status>(root, { ...input, mode })
        setStatus(next)
        snapshot(draft)
      }
    } catch (e) {
      report(message(e))
    } finally {
      pending(false)
    }
  }

  return {
    sample,
    picking,
    choose,
    selectSample,
    mode,
    setMode,
    pinned: !!pin,
    unpin,
    node,
    target,
    open,
    submit,
    status,
    info,
    busy,
    requesting,
    running,
    inspectError,
    error: error || status?.error,
    stale: stamp !== draft,
  }
}
export type DebugSession = ReturnType<typeof useDebug>
