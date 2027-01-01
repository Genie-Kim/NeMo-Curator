import { useRef, useState } from 'react'
import {
  Check,
  FileText,
  Plus,
  RotateCcw,
  SlidersHorizontal,
  Trash2,
  WholeWord,
} from 'lucide-react'
import type { Model } from './api'
import type { Draft, Length, Profile } from './editor-api'
import { CopyText, Notice, Select } from './ui'
import './node-editor.css'

type Variables = { required: string[]; optional: string[] }
type Props = {
  stage: string
  draft: Draft
  fields: Record<string, Variables>
  update: (next: Draft) => void
}
type Pipeline = Draft['settings']['pipeline']

const variableHints: Record<string, string> = {
  question: '입력 질문',
  reference: '생성 모델에만 제공하는 정답과 힌트',
  conditions: '캡션에 필요한 사실과 위치 정보',
  requires_both: '두 이미지가 모두 필요한지 여부',
  image_count: '입력 이미지 수',
  attempt: '현재 시도 번호',
  candidate: '검수할 생성 결과',
  kind: '캡션 유형',
  response_language: '응답 언어',
  brief: '출력 프로필이 없을 때만 짧은 답변을 요청하는 표현',
  field: '길이와 표기 규칙을 적용할 필드',
  language: '프로필에 지정한 언어',
  terms: '필수 용어 목록',
  term_map: '선택 용어 표기 규칙',
  length: '출력 길이 지시문',
  feedback: '재시도할 때 전달하는 형식 교정 안내',
}

// Match string.Template's two variable forms and its escaped dollar sign.
function checkVariables(text: string, fields: Variables) {
  const names = new Set<string>()
  const tokens = /\$(?:\$|\{([a-z_][a-z_0-9]*)\}|([a-z_][a-z_0-9]*)|())/gi
  let malformed = false
  for (const [, braced, plain, invalid] of text.matchAll(tokens)) {
    if (invalid !== undefined) malformed = true
    if (braced || plain) names.add(braced || plain)
  }
  if (malformed) return { names, error: '변수 형식을 확인하세요. 달러 기호는 $$로 입력하세요.' }
  const allowed = [...fields.required, ...fields.optional]
  const unknown = [...names].filter((name) => !allowed.includes(name))
  const missing = fields.required.filter((name) => !names.has(name))
  if (unknown.length)
    return { names, error: '이 단계에서 사용할 수 없는 변수입니다. ' + unknown.join(', ') }
  if (missing.length) return { names, error: '필수 변수를 추가하세요. ' + missing.join(', ') }
  return { names }
}

function TemplateEditor({ stage, draft, fields, update }: Props) {
  const area = useRef<HTMLTextAreaElement>(null)
  const [retry, setRetry] = useState(false)
  const { templates } = draft
  const retryKey = 'retry_' + stage
  const key = retry && retryKey in templates ? retryKey : stage
  const text = templates[key] || ''
  const guidance = templates.guidance && JSON.parse(templates.guidance)[key]
  const variables = fields[key]
  const check = variables && checkVariables(text, variables)
  const change = (value: string) => update({ ...draft, templates: { ...templates, [key]: value } })
  function insert(name: string) {
    const input = area.current!
    const { selectionStart: start, selectionEnd: end } = input
    const token = '${' + name + '}'
    change(text.slice(0, start) + token + text.slice(end))
    requestAnimationFrame(() => {
      input.focus({ preventScroll: true })
      input.setSelectionRange(start + token.length, start + token.length)
    })
  }
  return (
    <div className="ne-template">
      {retryKey in templates && (
        <div className="ne-variants" role="group" aria-label="시도별 프롬프트">
          <button type="button" aria-pressed={!retry} onClick={() => setRetry(false)}>
            첫 생성
          </button>
          <button type="button" aria-pressed={retry} onClick={() => setRetry(true)}>
            참조 없는 재시도
          </button>
        </div>
      )}
      <div className="ne-paper">
        <div className="between">
          <code>{key}.txt</code>
          <div className="actions">
            <small>{Array.from(text).length.toLocaleString('ko')}자</small>
            <CopyText text={text} />
          </div>
        </div>
        <textarea
          key={key}
          aria-label={stage === 'profile' ? '프로필 템플릿 편집' : '프롬프트 편집'}
          spellCheck={false}
          ref={area}
          value={text}
          aria-invalid={!!check?.error}
          onChange={(e) => change(e.target.value)}
        />
      </div>
      {variables && (
        <div className="ne-variables">
          <small>변수를 누르면 커서 위치에 삽입됩니다. 필수 변수는 한 번 이상 포함하세요.</small>
          {(['required', 'optional'] as const).map(
            (group) =>
              variables[group].length > 0 && (
                <div key={group} className="ne-chips">
                  <b>{group === 'required' ? '필수' : '선택'}</b>
                  <div>
                    {variables[group].map((name) => {
                      const used = check.names.has(name)
                      return (
                        <button
                          type="button"
                          key={name}
                          aria-label={name + ' 삽입'}
                          title={variableHints[name]}
                          className={used ? 'used' : group === 'required' ? 'missing' : ''}
                          onClick={() => insert(name)}
                        >
                          {used ? <Check size={13} /> : <Plus size={13} />}
                          {name}
                        </button>
                      )
                    })}
                  </div>
                </div>
              ),
          )}
          {check.error && (
            <small className="red" role="alert">
              {check.error}
            </small>
          )}
        </div>
      )}
      {guidance && (
        <details>
          <summary>최적화 지시문 · 읽기 전용</summary>
          <pre>{JSON.stringify(guidance, null, 2)}</pre>
        </details>
      )}
    </div>
  )
}

function NumberField({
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

function Effort({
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

function ModelEditor({
  stage,
  draft,
  update,
  teacher,
}: Pick<Props, 'stage' | 'draft' | 'update'> & { teacher: boolean }) {
  const [shared, setShared] = useState(false)
  const { settings } = draft
  const { pipeline } = settings
  const role = teacher ? 'teacher' : 'judge'
  const roleName = teacher ? 'Teacher' : 'Judge'
  const override = pipeline.node_models?.[stage]
  const model = shared ? settings[role] : (override ?? settings[role])
  function setOverride(next?: Model) {
    const node_models = { ...pipeline.node_models }
    if (next) node_models[stage] = next
    else delete node_models[stage]
    update({ ...draft, settings: { ...settings, pipeline: { ...pipeline, node_models } } })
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

function ProfileFields({
  profile,
  profiles,
  solve,
  change,
}: {
  profile: Profile
  profiles: Profile[]
  solve: boolean
  change: (patch: Partial<Profile>) => void
}) {
  const lengthKey = solve ? 'sft_length' : 'caption_length'
  const effortKey = solve ? 'reasoning_effort' : 'caption_effort'
  const length = profile[lengthKey]
  const range = length && typeof length === 'object' ? length : null
  const setLength = (value: Length | null) => change({ [lengthKey]: value })
  const terms = (profile.required_terms || []).join('\n')
  const map = Object.entries(profile.term_map || {})
  const duplicate = profiles.some((p) => p !== profile && p.name === profile.name)
  const invalid = !/^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$/.test(profile.name)
  return (
    <>
      <div className="pair">
        <label>
          프로필 이름
          <input
            value={profile.name}
            required
            maxLength={64}
            aria-invalid={invalid || duplicate}
            onChange={(e) => change({ name: e.target.value })}
            spellCheck={false}
          />
        </label>
        <label>
          언어
          <Select
            aria-label="언어"
            value={profile.language}
            onChange={(e) => change({ language: e.target.value as Profile['language'] })}
          >
            <option value="ko">한국어</option>
            <option value="en">영어</option>
          </Select>
        </label>
      </div>
      {(duplicate || invalid) && (
        <small className="red" role="alert">
          {duplicate
            ? '이미 사용 중인 프로필 이름입니다.'
            : '영문 또는 숫자로 시작하고 영문, 숫자, 점, 하이픈, 밑줄만 사용하세요.'}
        </small>
      )}
      <div className="pair">
        <label>
          {solve ? '풀이 길이' : '캡션 길이'}
          <Select
            aria-label={solve ? '풀이 길이' : '캡션 길이'}
            value={range ? 'range' : String(length || '')}
            onChange={(e) => {
              const value = e.target.value
              setLength(
                value === 'range' ? { min_chars: 100, max_chars: 200 } : (value as Length) || null,
              )
            }}
          >
            <option value="">제한 없음</option>
            <option value="short">짧게 · {profile.language === 'ko' ? '20–90' : '35–160'}자</option>
            <option value="medium">
              보통 · {profile.language === 'ko' ? '91–180' : '161–320'}자
            </option>
            <option value="long">
              길게 · {profile.language === 'ko' ? '181–360' : '321–640'}자
            </option>
            <option value="range">직접 지정</option>
          </Select>
        </label>
        <Effort
          value={profile[effortKey]}
          inherit
          change={(v) => change({ [effortKey]: v || null })}
        />
      </div>
      {range && (
        <>
          <div className="pair">
            <NumberField
              label="최소 글자 수"
              value={range.min_chars}
              change={(min_chars) => setLength({ ...range, min_chars })}
            />
            <NumberField
              label="최대 글자 수"
              min={range.min_chars || 1}
              value={range.max_chars}
              change={(max_chars) => setLength({ ...range, max_chars })}
            />
          </div>
          {range.min_chars > range.max_chars && (
            <small className="red">최대 글자 수를 최소 글자 수 이상으로 지정하세요.</small>
          )}
        </>
      )}
      <small>
        길이는 공백과 문장부호를 포함합니다. {solve && '최종 답은 제외합니다. '}추론 강도는 이{' '}
        {solve ? '풀이' : '캡션'}의 생성 단계에 적용됩니다.
      </small>
      <label>
        필수 용어
        <textarea
          value={terms}
          rows={3}
          placeholder="한 줄에 한 용어씩 입력하세요."
          onChange={(e) => change({ required_terms: e.target.value.split('\n') })}
          onBlur={() => {
            const normalized = terms
              .split('\n')
              .map((term) => term.trim())
              .filter(Boolean)
            if (terms !== normalized.join('\n') || (!terms && profile.required_terms?.length))
              change({ required_terms: normalized })
          }}
        />
      </label>
      {map.length > 0 && (
        <details>
          <summary>용어 표기 규칙 · 읽기 전용</summary>
          {map.map(([from, to]) => (
            <p key={from}>
              {from} → {to}
            </p>
          ))}
        </details>
      )}
    </>
  )
}

function Profiles(props: Props) {
  const { stage, draft, update } = props
  const { pipeline } = draft.settings
  const { profiles } = pipeline
  const [selected, select] = useState(0)
  const index = Math.min(selected, profiles.length - 1)
  const profile = profiles[index]
  function replace(items: Profile[]) {
    const next = { ...pipeline, profiles: items }
    if (!items.length) next.profile_mode = 'all'
    update({ ...draft, settings: { ...draft.settings, pipeline: next } })
  }
  function add() {
    let n = profiles.length + 1
    while (profiles.some((p) => p.name === 'profile-' + n)) n++
    replace([...profiles, { name: 'profile-' + n, language: 'ko' }])
    select(profiles.length)
  }
  function remove() {
    replace(profiles.filter((_, i) => i !== index))
    select(Math.max(0, index - 1))
  }
  return (
    <div className="fields">
      <Notice>
        프로필 이름, 언어와 필수 용어는 풀이와 캡션이 공유합니다. 길이와 추론 강도는 각 생성
        노드에서 따로 지정합니다.
      </Notice>
      <div className="ne-picker">
        {profile && (
          <Select
            aria-label="편집할 프로필"
            value={index}
            onChange={(e) => select(Number(e.target.value))}
          >
            {profiles.map((p, i) => (
              <option key={i} value={i}>
                {p.name || '이름 없음'}
              </option>
            ))}
          </Select>
        )}
        <button type="button" onClick={add}>
          <Plus size={16} />
          프로필 추가
        </button>
        {profile && (
          <button type="button" aria-label="프로필 삭제" title="프로필 삭제" onClick={remove}>
            <Trash2 size={16} />
          </button>
        )}
      </div>
      {profile ? (
        <ProfileFields
          profile={profile}
          profiles={profiles}
          solve={stage === 'solve'}
          change={(patch) =>
            replace(profiles.map((p, i) => (i === index ? { ...p, ...patch } : p)))
          }
        />
      ) : (
        <small>
          설정된 프로필이 없습니다. 언어, 길이, 필수 용어를 지정하려면 프로필을 추가하세요.
        </small>
      )}
      {draft.templates.profile != null && (
        <details>
          <summary>공통 프로필 템플릿</summary>
          <small>
            프로필을 사용할 때 생성 및 검수 프롬프트 뒤에 추가됩니다. 조건 검수 단계는 제외합니다.
          </small>
          <TemplateEditor {...props} stage="profile" />
        </details>
      )}
    </div>
  )
}

export function NodeEditor(props: Props) {
  const { stage } = props
  const teacher = stage === 'solve' || stage === 'caption'
  const judge = ['judge_solution', 'judge_caption', 'judge_conditions'].includes(stage)
  const [tab, setTab] = useState('prompt')
  const tabs = [
    { id: 'prompt', title: '프롬프트', icon: FileText },
    { id: 'model', title: '모델 설정', icon: SlidersHorizontal },
    ...(teacher ? [{ id: 'profiles', title: '출력 프로필', icon: WholeWord }] : []),
  ]
  return (
    <section className="node-editor">
      {teacher || judge ? (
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
          {tab === 'prompt' && <TemplateEditor {...props} />}
          {tab === 'model' && <ModelEditor {...props} teacher={teacher} />}
          {tab === 'profiles' && teacher && <Profiles {...props} />}
        </>
      ) : (
        <PipelineEditor {...props} />
      )}
    </section>
  )
}

function PipelineEditor({ stage, draft, update }: Props) {
  const { pipeline } = draft.settings
  const patch = (next: Partial<Pipeline>) =>
    update({
      ...draft,
      settings: { ...draft.settings, pipeline: { ...pipeline, ...next } },
    })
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
            onChange={(e) => patch({ profile_mode: e.target.value as Pipeline['profile_mode'] })}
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
