import { useRef, useState } from 'react'
import { Check, Plus } from 'lucide-react'
import { CopyText } from '../ui'
import type { Variables } from '../editor-api'
import type { NodeEditorProps } from './fields'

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

export function TemplateEditor({ stage, draft, fields, update }: NodeEditorProps) {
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
