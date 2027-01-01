import { useMemo, useState } from 'react'
import { api } from './api'
import { useEditorJob, usePreview } from './editor-jobs'
import type { Choice, Draft, EditorJob, TrialInput } from './editor-api'
import { path } from './workflow'
import type { RolloutResult } from './rollout'

export type Mode = 'node' | 'from' | 'to' | 'all'
type Selection = Pick<TrialInput, 'run' | 'job_id' | 'sample_id' | 'profile'>
type Candidate = { answer?: string; explanation?: string; text?: string }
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
type Execute = Selection & {
  draft: Draft
  node: string
  cache: string | null
  pinned: boolean
  mode: Mode
}

// Keep IDs in the editor so closing a dialog or editing a prompt doesn't
// unpin the node. Only the server owns the pinned inputs and cached outputs.
export function useDebug(url: string, draft: Draft, active: boolean) {
  const root = url + '/debug'
  const [sample, setSample] = useState<Selection>()
  const [picking, choose] = useState(true)
  const [node, setNode] = useState('')
  const [mode, setMode] = useState<Mode>('all')
  const [pin, setPin] = useState<string | null>(null)
  const [pinning, setPinning] = useState(false)
  const [pinError, setPinError] = useState('')
  const session = useEditorJob<EditorJob<DebugResult>, Execute>(url, 'debug')
  const { job: status, busy: running } = session
  const requesting = session.pending || pinning
  const busy = running || requesting
  const graph = draft.settings.pipeline.workflow!
  const request = useMemo(
    () =>
      active && !picking && sample && !running
        ? { draft, ...sample, node, cache: pin, pinned: !!pin }
        : null,
    [active, picking, sample, running, node, pin, draft, status?.result],
  )
  const { data: info, error: inspectError } = usePreview<Inspect>(root + '/inspect', request)

  function unpin() {
    setPin(null)
    setSample((current) => current && { ...current })
    setPinError('')
    session.reset()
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
    setPinError('')
    if (action === 'stop') return session.stop()
    if (!info || !request || running) return
    const input = { ...request, node: info.node, cache: info.cache }
    if (action === 'run') return session.start({ ...input, mode })

    setPinning(true)
    try {
      const fixed = await api<Inspect>(root + '/pin', input)
      setPin(fixed.cache)
      setNode(fixed.node)
      if (mode === 'to' || mode === 'all') setMode('node')
      session.reset()
    } catch (e) {
      setPinError((e as Error).message)
    } finally {
      setPinning(false)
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
    error: pinError || session.error || status?.error,
    stale: session.snapshot !== draft,
  }
}
export type DebugSession = ReturnType<typeof useDebug>
