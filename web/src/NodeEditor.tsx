import { useState } from 'react'
import { FileText, RotateCcw, SlidersHorizontal, WholeWord } from 'lucide-react'
import type { Model, WorkflowNode } from './api'
import { modelRoles, type ModelRole, type PipelineSettings } from './editor-api'
import { Effort, NumberField, patchPipeline, type NodeEditorProps } from './node/fields'
import { ProfileEditor } from './node/ProfileEditor'
import { TemplateEditor } from './node/TemplateEditor'
import { CopyText, Notice, Select } from './ui'
import './node-editor.css'

export function NodeEditor(props: NodeEditorProps) {
  const { stage, draft, update } = props
  const node = draft.settings.pipeline.workflow?.nodes.find((n) => n.id === stage)
  const custom = node?.op === 'rewrite' || node?.op === 'review'
  const role = custom ? (node.op === 'rewrite' ? 'teacher' : 'judge') : modelRoles.get(stage)
  const teacher = role === 'teacher'
  const [tab, setTab] = useState('prompt')
  const tabs = [
    { id: 'prompt', title: '프롬프트', icon: FileText },
    { id: 'model', title: '모델 설정', icon: SlidersHorizontal },
    ...(teacher ? [{ id: 'profiles', title: '출력 프로필', icon: WholeWord }] : []),
  ]
  return (
    <section className="node-editor">
      {role ? (
        <>
          <div className="switch" role="group" aria-label="노드 편집 항목">
            {tabs.map(({ id, title, icon: Icon }) => (
              <button
                type="button"
                key={id}
                className={tab === id ? 'selected' : ''}
                aria-pressed={tab === id}
                onClick={() => setTab(id)}
              >
                <Icon size={16} />
                {title}
              </button>
            ))}
          </div>
          {tab === 'prompt' &&
            (custom ? (
              <div className="ne-template">
                <Notice>
                  <span>
                    {teacher
                      ? '직전 후보를 어떻게 고칠지 적으세요.'
                      : '직전 후보에서 어떤 오류를 찾아 반려할지 적으세요.'}{' '}
                    이미지와 후보, 질문 또는 캡션 유형, 출력 프로필이 자동으로 전달됩니다.
                    정답·힌트·캡션 조건은 별도로 전달되지 않습니다. 변수 없이 지시문만 입력하세요.
                  </span>
                </Notice>
                <div className="ne-paper">
                  <div className="between">
                    <b>노드 지시문</b>
                    <CopyText text={node.prompt || ''} />
                  </div>
                  <textarea
                    aria-label="프롬프트 편집"
                    value={node.prompt || ''}
                    required
                    maxLength={16000}
                    onChange={(e) => update(patchNode(draft, stage, { prompt: e.target.value }))}
                  />
                </div>
                {!node.prompt?.trim() && <Notice error>지시문을 입력하세요.</Notice>}
              </div>
            ) : (
              <TemplateEditor {...props} />
            ))}
          {tab === 'model' && (
            <ModelEditor {...props} role={role} custom={custom ? node : undefined} />
          )}
          {tab === 'profiles' && teacher && <ProfileEditor {...props} />}
        </>
      ) : (
        <PipelineFields {...props} />
      )}
    </section>
  )
}

function patchNode(draft: NodeEditorProps['draft'], stage: string, patch: Partial<WorkflowNode>) {
  const workflow = draft.settings.pipeline.workflow!
  const nodes = workflow.nodes.map((n) => (n.id === stage ? { ...n, ...patch } : n))
  return patchPipeline(draft, { workflow: { ...workflow, nodes } })
}

function ModelEditor({
  stage,
  draft,
  update,
  role,
  custom,
}: NodeEditorProps & { role: ModelRole; custom?: WorkflowNode }) {
  const [shared, setShared] = useState(false)
  const { settings } = draft
  const { pipeline } = settings
  const teacher = role === 'teacher'
  const roleName = teacher ? 'Teacher' : 'Judge'
  const override = custom ? custom.model : pipeline.node_models?.[stage]
  const model = shared ? settings[role] : (override ?? settings[role])
  function setOverride(next?: Model) {
    if (custom) {
      update(patchNode(draft, stage, { model: next }))
      return
    }
    const node_models = { ...pipeline.node_models }
    if (next) node_models[stage] = next
    else delete node_models[stage]
    update(patchPipeline(draft, { node_models }))
  }
  function change(patch: Partial<Model>) {
    const next = { ...model, ...patch }
    if (shared) update({ ...draft, settings: { ...settings, [role]: next } })
    else setOverride(next)
  }
  return (
    <div className="fields">
      <div className="ne-scope">
        <div className="ne-variants" role="group" aria-label="모델 설정 범위">
          <button type="button" aria-pressed={!shared} onClick={() => setShared(false)}>
            이 노드만
          </button>
          <button type="button" aria-pressed={shared} onClick={() => setShared(true)}>
            {roleName} 기본값
          </button>
        </div>
        {!shared && override && (
          <button type="button" className="small" onClick={() => setOverride()}>
            <RotateCcw size={14} />
            기본값으로 복원
          </button>
        )}
      </div>
      <Notice>
        <span>
          {shared
            ? `이 데이터셋의 ${teacher ? '생성' : '검수'} 노드가 공유하는 기본값입니다. 개별 설정이 있는 노드는 영향을 받지 않습니다.`
            : override
              ? `이 노드는 개별 설정을 사용합니다. 기본값으로 복원하면 ${roleName} 설정을 다시 따릅니다.`
              : `현재 ${roleName} 기본값을 사용합니다. 값을 수정하면 이 노드의 모델 설정이 분리됩니다.`}
          {teacher && ' 출력 프로필에 지정한 추론 강도가 우선합니다.'}
        </span>
      </Notice>
      <label>
        모델 이름
        <input
          required
          value={model.model}
          onChange={(e) => change({ model: e.target.value })}
          spellCheck={false}
        />
      </label>
      {(!model.model.trim() || model.model.trim().startsWith('-')) && (
        <small className="red">모델 이름을 입력하세요. 하이픈으로 시작할 수 없습니다.</small>
      )}
      {model.effort != null && (
        <Effort value={model.effort} change={(effort) => change({ effort })} />
      )}
      {(model.temperature != null || model.max_tokens != null) && (
        <div className="pair">
          {model.temperature != null && (
            <NumberField
              label="Temperature"
              value={model.temperature}
              min={0}
              max={2}
              step="any"
              change={(temperature) => change({ temperature })}
            />
          )}
          {model.max_tokens != null && (
            <NumberField
              label="Max tokens"
              value={model.max_tokens}
              change={(max_tokens) => change({ max_tokens })}
            />
          )}
        </div>
      )}
    </div>
  )
}

function PipelineFields({ stage, draft, update }: NodeEditorProps) {
  const { pipeline } = draft.settings
  const patch = (next: Partial<PipelineSettings>) => update(patchPipeline(draft, next))
  if (stage === 'loading')
    return (
      <div className="fields">
        <NumberField
          label="동시 작업 수"
          value={pipeline.workers}
          max={128}
          change={(workers) => patch({ workers })}
        />
        <small>
          생성 시작 시 기본으로 사용할 값입니다. 서버가 허용하는 동시 요청 수를 확인하세요.
        </small>
        <label>
          출력 프로필 적용 방식
          <Select
            aria-label="출력 프로필 적용 방식"
            value={pipeline.profile_mode}
            disabled={!pipeline.profiles.length}
            onChange={(e) =>
              patch({ profile_mode: e.target.value as PipelineSettings['profile_mode'] })
            }
          >
            <option value="all">모든 프로필로 생성</option>
            <option value="sample">작업별 프로필 1개 선택</option>
          </Select>
        </label>
        <small>
          {pipeline.profiles.length
            ? '작업별로 1개를 선택하면 같은 데이터와 설정으로 다시 실행해도 동일한 프로필이 적용됩니다.'
            : '생성 노드의 출력 프로필에서 프로필을 추가하면 적용 방식을 선택할 수 있습니다.'}
        </small>
      </div>
    )
  const blind = 'retry_solve' in draft.templates || 'retry_caption' in draft.templates
  return (
    <div className="fields">
      <NumberField
        label="최대 시도 횟수"
        value={pipeline.candidates}
        min={blind ? 2 : 1}
        change={(candidates) => patch({ candidates })}
      />
      <small>
        풀이와 캡션에 공통으로 적용하며 첫 시도도 포함합니다.{' '}
        {blind && '참조 없는 재시도를 위해 2회 이상 지정하세요.'}
      </small>
      {stage === 'check-solve' && (
        <>
          <NumberField
            label="정답 허용 오차"
            min={0}
            step="any"
            value={pipeline.tolerance}
            change={(tolerance) => patch({ tolerance })}
          />
          <small>
            숫자 답과 정답의 절대 차이가 이 값 이하면 통과합니다. 0이면 정확히 일치해야 합니다.
          </small>
        </>
      )}
    </div>
  )
}
