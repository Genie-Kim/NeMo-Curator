import { useState } from 'react'
import { Plus, Trash2 } from 'lucide-react'
import type { Length, Profile } from '../editor-api'
import { Notice, Select } from '../ui'
import { Effort, NumberField, patchPipeline, type NodeEditorProps } from './fields'
import { TemplateEditor } from './TemplateEditor'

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

export function ProfileEditor(props: NodeEditorProps) {
  const { stage, draft, update } = props
  const { pipeline } = draft.settings
  const { profiles } = pipeline
  const [selected, select] = useState(0)
  const index = Math.min(selected, profiles.length - 1)
  const profile = profiles[index]
  function replace(items: Profile[]) {
    update(
      patchPipeline(draft, {
        profiles: items,
        profile_mode: items.length ? pipeline.profile_mode : 'all',
      }),
    )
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
