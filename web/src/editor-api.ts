import type { Attempt, Config, Workflow } from './api'
import type { RolloutResult } from './rollout'
import type { ModelRole } from './registry'

export type Length = 'short' | 'medium' | 'long' | { min_chars: number; max_chars: number }

export type Profile = {
  name: string
  language: 'ko' | 'en'
  sft_length?: Length | null
  caption_length?: Length | null
  reasoning_effort?: string | null
  caption_effort?: string | null
  required_terms?: string[]
  term_map?: Record<string, string>
}

export type PipelineSettings = Pick<
  Config['pipeline'],
  'node_models' | 'workers' | 'candidates' | 'tolerance' | 'workflow' | 'rollouts' | 'curation'
> & {
  profiles: Profile[]
  profile_mode: 'all' | 'sample'
}

export type Draft = {
  version: string
  revision: string
  templates: Record<string, string>
  settings: Pick<Config, ModelRole> & { pipeline: PipelineSettings }
}

export type Variables = { required: string[]; optional: string[] }

export type Recipe = Draft & {
  active: string
  quality_mode: string
  task: Pick<Config['pipeline'], 'backend' | 'sft' | 'conditioning' | 'captions'>
  default_workflow: Workflow
  fields: Record<string, Variables>
  versions: {
    name: string
    parent?: string
    created_at?: number
    note?: string
    node_count?: number
    source: 'base' | 'manual' | 'optimizer' | 'rsi'
  }[]
}

export function draftOf({
  version,
  revision,
  templates,
  settings,
  default_workflow,
}: Recipe): Draft {
  // Pin the effective graph in newly saved versions even when editing an older recipe.
  const pipeline = {
    ...settings.pipeline,
    workflow: settings.pipeline.workflow ?? default_workflow,
  }
  return { version, revision, templates, settings: { ...settings, pipeline } }
}

export type Choice = {
  id: number
  sample_id: string
  kind: string
  profile: string | null
  question: string | null
  stage: string
  images: number
}

export type TrialInput = {
  run: string | null
  job_id: number
  sample_id: string
  profile: string | null
  baseline: boolean
  reuse?: string
}

type TrialAttempt = Pick<Attempt, 'attempt' | 'rejection' | 'generation_mode' | 'rejected_by'> & {
  steps?: string[]
  chars?: number
  review?: Pick<NonNullable<Attempt['review']>, 'visual' | 'logic' | 'coverage' | 'standalone'>
  condition_review?: {
    checks: Omit<NonNullable<Attempt['condition_review']>['checks'][number], 'quote'>[]
  }
}

export type Evaluation = RolloutResult & {
  status: string
  attempts: TrialAttempt[]
  text: string
  version: string
  model: string
  profile: string | null
  error?: string
}

type Comparison = Pick<Choice, 'sample_id' | 'question' | 'kind'> & {
  job_id: number
  images: boolean[]
  before: Evaluation | null
  after: Evaluation
  source: 'checkpoint' | 'generated' | null
}

export type EditorJob<Result> = {
  id: string
  state: 'running' | 'completed' | 'error' | 'stopping' | 'stopped'
  stage: string
  attempt: number
  result?: Result
  error?: string
}

export type Trial = TrialInput & EditorJob<Comparison> & { version: string }
