import type { Draft, PipelineSettings, Recipe } from '../editor-api'
import { Select } from '../ui'

export type NodeEditorProps = {
  stage: string
  draft: Draft
  fields: Recipe['fields']
  update: (next: Draft) => void
}

export function patchPipeline(draft: Draft, patch: Partial<PipelineSettings>): Draft {
  const { settings } = draft
  return { ...draft, settings: { ...settings, pipeline: { ...settings.pipeline, ...patch } } }
}

export function NumberField({
  label,
  value,
  change,
  min = 1,
  max,
  step = 1,
}: {
  label: string
  value: number
  change: (v: number) => void
  min?: number
  max?: number
  step?: number | 'any'
}) {
  return (
    <label>
      {label}
      <input
        type="number"
        min={min}
        max={max}
        required
        step={step}
        value={Number.isFinite(value) ? value : ''}
        onChange={(e) => change(e.target.valueAsNumber)}
      />
    </label>
  )
}

export function Effort({
  value,
  change,
  inherit = false,
}: {
  value?: string | null
  change: (v: string) => void
  inherit?: boolean
}) {
  return (
    <label>
      추론 강도
      <Select aria-label="추론 강도" value={value || ''} onChange={(e) => change(e.target.value)}>
        {inherit && <option value="">모델 설정 사용</option>}
        {['low', 'medium', 'high', 'xhigh'].map((level) => (
          <option key={level}>{level}</option>
        ))}
      </Select>
    </label>
  )
}
