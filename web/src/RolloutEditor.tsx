import { registry } from './registry'
import { useId, useState } from 'react'
import { Layers3, Plus, Trash2 } from 'lucide-react'
import { Dialog, Select } from './ui'
import { NumberField } from './node/fields'
import { branches, branchName, path, stageTitle, workflowError } from './workflow'
import type { Draft } from './editor-api'
import type { Workflow } from './api'
import {
  costHint,
  judgeCount,
  rolloutIssue,
  outputKind,
  rangePath,
  type Rollout,
  type Rubric,
} from './rollout'

function rubric(kind: Rubric['kind'], weight = 1): Rubric {
  if (kind === 'length') return { kind, weight, min_chars: 30, max_chars: 250 }
  if (kind === 'judge')
    return {
      kind,
      weight,
      prompt:
        '이미지로 확인할 수 있는 근거가 충분하고, 요청한 내용을 정확하고 자연스럽게 설명할수록 높은 점수를 주세요. 근거 없는 추측이나 반복은 감점하세요.',
    }
  return { kind, weight }
}

function RubricEditor({
  index,
  rule,
  target,
  update,
  remove,
}: {
  index: number
  rule: Rubric
  target: ReturnType<typeof outputKind>
  update: (rule: Rubric) => void
  remove?: () => void
}) {
  const title = '루브릭 ' + (index + 1)
  return (
    <section className="rubric">
      <div className="rubric-fields">
        <label>
          {title}
          <Select
            aria-label={title + ' 유형'}
            value={rule.kind}
            onChange={(e) => update(rubric(e.target.value as Rubric['kind'], rule.weight))}
          >
            {Object.entries(registry.rubrics).map(([id, spec]) => (
              <option
                key={id}
                value={id}
                disabled={target ? !spec.outputs.includes(target) : !spec.calls_model}
              >
                {spec.title}
                {id === 'answer' ? ' · SFT' : ''}
              </option>
            ))}
          </Select>
        </label>
        <label>
          가중치
          <input
            aria-label={title + ' 가중치'}
            type="number"
            required
            min={1}
            max={100}
            value={Number.isFinite(rule.weight) ? rule.weight : ''}
            onChange={(e) => update({ ...rule, weight: e.target.valueAsNumber })}
          />
        </label>
        <button
          className="bare"
          type="button"
          aria-label={title + ' 삭제'}
          title={title + ' 삭제'}
          disabled={!remove}
          onClick={remove}
        >
          <Trash2 />
        </button>
      </div>
      {rule.kind === 'judge' ? (
        <label>
          Judge 프롬프트
          <textarea
            aria-label={title + ' 프롬프트'}
            required
            rows={3}
            maxLength={4000}
            value={rule.prompt ?? ''}
            onChange={(e) => update({ ...rule, prompt: e.target.value })}
          />
          <small>
            {target === 'decision'
              ? '통과한 검수 판정의 적절성을 평가합니다.'
              : '이미지와 구간의 출력 문장을 평가합니다.'}{' '}
            정답이나 힌트를 직접 적지 마세요.
          </small>
        </label>
      ) : rule.kind === 'answer' ? (
        <small>
          정답과 별칭을 허용 오차 안에서 대조합니다. 오답은 가중치와 관계없이 반려됩니다.
        </small>
      ) : (
        <>
          <div className="pair">
            {(['min_chars', 'max_chars'] as const).map((key) => {
              const name = (key === 'min_chars' ? '최소' : '최대') + ' 글자 수'
              return (
                <label key={key}>
                  {name}
                  <input
                    aria-label={title + ' ' + name}
                    type="number"
                    min={0}
                    value={rule[key] ?? ''}
                    placeholder="제한 없음"
                    onChange={(e) =>
                      update({
                        ...rule,
                        [key]: e.target.value ? e.target.valueAsNumber : undefined,
                      })
                    }
                  />
                </label>
              )
            })}
          </div>
          <small>
            해설은 최종 답을 제외하고, 단답형은 답만, 캡션은 전체를 셉니다. 범위 안에 들면 100점,
            벗어나면 0점입니다.
          </small>
        </>
      )}
    </section>
  )
}

function newRange(): Rollout {
  return { input: '', output: '', count: 3, min_score: 0, rubrics: [rubric('judge')] }
}

function RangeEditor({
  graph,
  index,
  spec,
  change,
  remove,
}: {
  graph: Workflow
  index: number
  spec: Rollout
  change: (next: Rollout) => void
  remove?: () => void
}) {
  const title = '구간 ' + (index + 1)
  const { rubrics } = spec
  const steps = rangePath(graph, spec)
  const target = outputKind(graph, spec.output)
  return (
    <section className="rollout-range">
      <div className="between">
        <h3>{title}</h3>
        {remove && (
          <button type="button" className="small" onClick={remove} aria-label={title + ' 삭제'}>
            <Trash2 size={14} />
            구간 삭제
          </button>
        )}
      </div>
      <div className="pair">
        {(['input', 'output'] as const).map((k) => {
          const name = k === 'input' ? '입력 포트' : '출력 포트'
          return (
            <label key={k}>
              {name}
              <Select
                required
                aria-label={name}
                value={spec[k]}
                onChange={(e) => change({ ...spec, [k]: e.target.value })}
              >
                <option value="">노드 선택</option>
                {spec[k] && !graph.nodes.some((n) => n.id === spec[k]) && (
                  <option value={spec[k]} disabled>
                    {stageTitle(spec[k])} · 삭제됨
                  </option>
                )}
                {branches.map((branch) => {
                  const nodes = path(graph, branch)
                  return (
                    nodes.length > 0 && (
                      <optgroup key={branch} label={branchName(branch)}>
                        {nodes.map((id) => (
                          <option key={id} value={id}>
                            {stageTitle(id)}
                          </option>
                        ))}
                      </optgroup>
                    )
                  )
                })}
              </Select>
            </label>
          )
        })}
      </div>
      {steps.length > 0 && (
        <div className="rollout-path">입력 → {steps.map(stageTitle).join(' → ')} → 출력</div>
      )}
      <div className="pair">
        <NumberField
          label="롤아웃 횟수"
          value={spec.count}
          max={64}
          change={(count) => change({ ...spec, count })}
        />
        <NumberField
          label="최소 점수"
          value={spec.min_score}
          min={0}
          max={100}
          step="any"
          change={(min_score) => change({ ...spec, min_score })}
        />
      </div>
      <details className="rollout-filters">
        <summary>
          채점 전 필수 검사 · {spec.filters == null ? '기본값' : spec.filters.length + '개'}
        </summary>
        <p>통과한 후보만 순위를 매깁니다. 여기서 해제해도 최종 규칙 검사는 유지됩니다.</p>
        <div className="actions">
          {Object.entries(registry.filters).map(([id, title]) => {
            const selected = spec.filters ?? Object.keys(registry.filters)
            return (
              <label className="editor-toggle" key={id}>
                <input
                  type="checkbox"
                  checked={selected.includes(id)}
                  onChange={(e) =>
                    change({
                      ...spec,
                      filters: e.target.checked
                        ? [...selected, id]
                        : selected.filter((f) => f !== id),
                    })
                  }
                />
                {title}
              </label>
            )
          })}
        </div>
      </details>
      <h3>
        출력 채점 루브릭 <small>{rubrics.length} / 8</small>
      </h3>
      {rubrics.map((r, i) => (
        <RubricEditor
          key={i}
          index={i}
          rule={r}
          target={target}
          update={(value) =>
            change({ ...spec, rubrics: rubrics.map((item, j) => (i === j ? value : item)) })
          }
          remove={
            rubrics.length > 1
              ? () => change({ ...spec, rubrics: rubrics.filter((_, j) => i !== j) })
              : undefined
          }
        />
      ))}
      <button
        type="button"
        className="add-rubric"
        disabled={rubrics.length >= 8}
        onClick={() => change({ ...spec, rubrics: [...rubrics, rubric('judge')] })}
      >
        <Plus size={16} />
        루브릭 추가
      </button>
    </section>
  )
}

export function RolloutEditor({
  draft,
  demo,
  apply,
  close,
}: {
  draft: Draft
  demo: boolean
  apply: (ranges: Rollout[]) => void
  close: () => void
}) {
  const { workflow, rollouts } = draft.settings.pipeline
  const graph = workflow!
  const [enabled, toggle] = useState(!!rollouts?.length)
  const [ranges, set] = useState<Rollout[]>(() => (rollouts?.length ? rollouts : [newRange()]))
  const graphIssue = workflowError(graph)
  const issue = enabled ? graphIssue || rolloutIssue(graph, ranges) : ''
  const form = useId()
  const estimate = !issue && !graphIssue && costHint(graph, enabled ? ranges : [])
  const judge = ranges.some(judgeCount)
  return (
    <Dialog
      className="rollout-editor"
      title={
        <>
          <Layers3 size={19} />
          롤아웃 설정
        </>
      }
      close={close}
      footer={
        <>
          {issue ? (
            <small className="red" role="alert">
              {issue}
            </small>
          ) : (
            estimate && <small>{estimate}</small>
          )}
          <button type="button" onClick={close}>
            취소
          </button>
          <button className="primary" type="submit" form={form} disabled={!!issue}>
            초안에 적용
          </button>
        </>
      }
    >
      <form
        id={form}
        onSubmit={(e) => {
          e.preventDefault()
          if (!issue) apply(enabled ? ranges : [])
        }}
      >
        <label className="editor-toggle">
          <input type="checkbox" checked={enabled} onChange={(e) => toggle(e.target.checked)} />
          롤아웃 사용
        </label>
        {enabled ? (
          <>
            <div className="rollout-budget">
              <b>입력 포트부터 출력 포트까지 같은 입력으로 반복합니다.</b>
              <span>
                한 노드만 반복하려면 두 포트 모두 같은 노드를 선택하세요. 구간 밖의 노드는 한 번씩
                실행합니다.
              </span>
              <span>
                출력을 0~100점으로 채점해 최소 점수 이상인 가중평균 최고점 한 건만 다음 단계에
                전달합니다. 동점이면 먼저 생성된 후보를 선택합니다.
              </span>
              {judge && (
                <span>
                  LLM Judge · {draft.settings.judge.model} · 후보마다 Judge 루브릭당 최대 1회 추가
                  호출
                </span>
              )}
              {demo && judge && (
                <span>데모는 저장된 응답을 재생하며 LLM Judge 점수를 80점으로 고정합니다.</span>
              )}
            </div>
            {ranges.map((spec, i) => (
              <RangeEditor
                key={i}
                graph={graph}
                index={i}
                spec={spec}
                change={(value) => set(ranges.map((item, j) => (i === j ? value : item)))}
                remove={ranges.length > 1 ? () => set(ranges.filter((_, j) => i !== j)) : undefined}
              />
            ))}
            <button
              type="button"
              disabled={ranges.length >= registry.max_ranges}
              onClick={() => set([...ranges, newRange()])}
            >
              <Plus size={16} />
              구간 추가
            </button>
          </>
        ) : (
          <p className="muted">
            기본적으로 샘플마다 파이프라인을 한 번 실행합니다. 반복할 구간을 최대 두 개까지 지정하고
            구간별로 후보를 채점할 수 있습니다. 각 구간은 하나의 입력 포트와 하나의 출력 포트를
            사용합니다.
          </p>
        )}
      </form>
    </Dialog>
  )
}
