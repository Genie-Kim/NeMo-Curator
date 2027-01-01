import type { Attempt, Model } from './api'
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
export type Draft = {
  version: string
  revision: string
  templates: Record<string, string>
  settings: {
    teacher: Model
    judge: Model
    pipeline: {
      node_models?: Record<string, Model>
      workers: number
      candidates: number
      tolerance: number
      profiles: Profile[]
      profile_mode: 'all' | 'sample'
    }
  }
}
export type Recipe = Draft & {
  active: string
  fields: Record<string, { required: string[]; optional: string[] }>
  versions: {
    name: string
    parent?: string
    created_at?: number
    note?: string
    source: 'base' | 'manual' | 'optimizer'
  }[]
}
export function draftOf({ version, revision, templates, settings }: Recipe): Draft {
  return { version, revision, templates, settings }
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
export type Evaluation = {
  status: string
  attempts: (Pick<Attempt, 'attempt' | 'rejection' | 'generation_mode'> & {
    chars?: number
    review?: Pick<NonNullable<Attempt['review']>, 'visual' | 'logic' | 'coverage' | 'standalone'>
    condition_review?: {
      checks: Omit<NonNullable<Attempt['condition_review']>['checks'][number], 'quote'>[]
    }
  })[]
  text: string
  version: string
  model: string
  profile: string | null
  error?: string
}
export type Comparison = Pick<Choice, 'sample_id' | 'question' | 'kind'> & {
  job_id: number
  images: boolean[]
  before: Evaluation | null
  after: Evaluation
  source: 'checkpoint' | 'generated' | null
}
export type Trial = TrialInput & {
  version: string
  id: string
  state: 'running' | 'completed' | 'error' | 'stopping' | 'stopped'
  stage: string
  attempt: number
  result?: Comparison
  error?: string
}
