import { useEffect, useState } from 'react'
import { api, enc } from './api'
import type { Draft, EditorJob } from './editor-api'

// The editor owns jobs so closing a dialog doesn't stop polling. Debugging
// starts with a fresh sample selection, while trials and RSI restore the latest job.
export function useEditorJob<Job extends EditorJob<unknown>, Input extends { draft: Draft }>(
  url: string,
  action: 'trials' | 'debug' | 'rsi',
) {
  const path = url + '/' + action
  const [job, setJob] = useState<Job | null | undefined>(action === 'debug' ? null : undefined)
  const [submitted, remember] = useState<{ id: string; draft: Draft }>()
  const [pending, setPending] = useState(false)
  const [offline, setOffline] = useState(false)
  const [error, report] = useState('')
  const busy = job?.state === 'running' || job?.state === 'stopping'

  useEffect(() => {
    if (pending || (job !== undefined && !busy)) return
    const controller = new AbortController()
    async function read() {
      try {
        const next = await api<Job | null>(
          job ? path + '/' + enc(job.id) : path,
          undefined,
          controller.signal,
        )
        if (controller.signal.aborted) return
        setJob(next)
        report('')
      } catch (e) {
        if (controller.signal.aborted) return
        report((e as Error).message)
        setJob(null)
        setOffline(true)
      }
    }
    let timer: number
    if (job) timer = window.setTimeout(read, action === 'debug' ? 750 : 900)
    else read()
    return () => {
      controller.abort()
      clearTimeout(timer)
    }
  }, [job, busy, pending, path, action])

  async function submit(input?: Input) {
    if (pending || (input ? busy : !busy)) return false
    setPending(true)
    report('')
    setOffline(false)
    try {
      if (input) {
        const next = await api<Job>(path, input)
        setJob(next)
        remember({ id: next.id, draft: input.draft })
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

  function reset(reload = false) {
    setJob(reload ? undefined : null)
    setOffline(false)
    report('')
  }

  return {
    job,
    busy,
    pending,
    error,
    offline,
    snapshot: submitted && submitted.id === job?.id ? submitted.draft : undefined,
    retry: () => reset(true),
    reset: () => reset(),
    start: (input: Input) => submit(input),
    stop: () => submit(),
  }
}

type Preview<T> = { data?: T; error?: string }

// Read-only POSTs depend on memoized draft inputs. Never enable an action
// with a cost estimate or a pinned node from an earlier request.
export function usePreview<T>(path: string, request: object | null, delay = 0): Preview<T> {
  const [preview, setPreview] = useState<Preview<T> & { path: string; request: object }>()
  useEffect(() => {
    if (!request) return
    const controller = new AbortController()
    const timer = window.setTimeout(async () => {
      try {
        const data = await api<T>(path, request, controller.signal)
        if (!controller.signal.aborted) setPreview({ path, request, data })
      } catch (e) {
        if (!controller.signal.aborted) setPreview({ path, request, error: (e as Error).message })
      }
    }, delay)
    return () => {
      controller.abort()
      clearTimeout(timer)
    }
  }, [path, request, delay])
  return preview?.path === path && preview.request === request ? preview : {}
}
