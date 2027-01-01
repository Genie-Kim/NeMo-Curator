import { useId, useState } from 'react'
import { ListFilter, ArrowDownToLine, ArrowUpFromLine } from 'lucide-react'
import type { BatchCuration } from './api'
import { Dialog, Select } from './ui'
import { NumberField } from './node/fields'
import { engineLabels, inputLabels, outputLabels } from './Curation'

const defaults: BatchCuration = {
  engine: 'local',
  batch_size: 1024,
  min_input_chars: 0,
  max_input_chars: null,
  min_output_chars: 0,
  max_output_chars: null,
  dedup_input: 'exact',
  dedup_output: 'off',
  shard_rows: 0,
}
const limit = 10_000_000
const valid = (v: number, min = 0, max = limit) => Number.isInteger(v) && v >= min && v <= max

function lengthIssue(name: string, min: number, max?: number | null) {
  if (!valid(min) || (max != null && !valid(max, 1)))
    return (
      name +
      ' 최소 글자 수는 0 이상, 최대 글자 수는 1 이상이어야 합니다. 각각 1천만 이하의 정수를 입력하세요.'
    )
  if (max != null && min > max) return name + ' 최대 글자 수가 최소 글자 수보다 작습니다.'
}

function check(value: BatchCuration) {
  if (!valid(value.batch_size, 1, 65536)) return '배치 크기는 1~65,536 사이의 정수로 입력하세요.'
  if (!valid(value.shard_rows)) return '샤드당 행 수는 0~10,000,000 사이의 정수로 입력하세요.'
  return (
    lengthIssue('입력', value.min_input_chars, value.max_input_chars) ||
    lengthIssue('출력', value.min_output_chars, value.max_output_chars)
  )
}

function Choices<T extends string>({
  label,
  options,
  value,
  change,
}: {
  label: string
  options: Record<T, string>
  value: T
  change: (value: T) => void
}) {
  return (
    <label>
      {label}
      <Select aria-label={label} value={value} onChange={(e) => change(e.target.value as T)}>
        {(Object.keys(options) as T[]).map((key) => (
          <option key={key} value={key}>
            {options[key]}
          </option>
        ))}
      </Select>
    </label>
  )
}

function LengthFields({
  name,
  min,
  max,
  change,
}: {
  name: string
  min: number
  max?: number | null
  change: (min: number, max?: number | null) => void
}) {
  return (
    <div className="pair">
      <NumberField
        label={name + ' 최소 글자 수'}
        value={min}
        min={0}
        max={limit}
        change={(n) => change(n, max)}
      />
      <label>
        {name} 최대 글자 수
        <input
          type="number"
          min={1}
          max={limit}
          placeholder="제한 없음"
          value={max ?? ''}
          onChange={(e) => change(min, e.target.value ? e.target.valueAsNumber : null)}
        />
      </label>
    </div>
  )
}

export function CurationEditor({
  settings,
  sft,
  close,
  apply,
}: {
  settings?: BatchCuration | null
  sft: boolean
  close: () => void
  apply: (next?: BatchCuration) => void
}) {
  const form = useId()
  const [enabled, toggle] = useState(!!settings)
  const [value, setValue] = useState(settings ?? defaults)
  const patch = (part: Partial<BatchCuration>) => setValue((prev) => ({ ...prev, ...part }))
  const issue = enabled && check(value)
  return (
    <Dialog
      className="curation-editor"
      title={
        <>
          <ListFilter size={19} />
          배치 정제 설정
        </>
      }
      close={close}
      footer={
        <>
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
          if (!issue) apply(enabled ? value : undefined)
        }}
      >
        <div>
          <label className="editor-toggle">
            <input type="checkbox" checked={enabled} onChange={(e) => toggle(e.target.checked)} />
            배치 정제 사용
          </label>
          <small>
            데이터셋 실행 시 생성 전 입력과 검수 후 출력을 정제합니다. 샘플 테스트와 노드 디버깅에는
            적용하지 않습니다.
          </small>
        </div>
        {enabled && (
          <>
            <div className="curation-engine">
              <Choices
                label="처리 엔진"
                options={engineLabels}
                value={value.engine}
                change={(engine) => patch({ engine })}
              />
              <NumberField
                label="배치 크기"
                value={value.batch_size}
                max={65536}
                change={(batch_size) => patch({ batch_size })}
              />
              <NumberField
                label="샤드당 행 수"
                value={value.shard_rows}
                min={0}
                max={limit}
                change={(shard_rows) => patch({ shard_rows })}
              />
            </div>
            <small>
              {value.engine === 'nemo' && (
                <>
                  Linux 서버에 NeMo Curator를 설치해야 CPU로 텍스트를 정제할 수 있습니다.
                  <br />
                </>
              )}
              샤드당 행 수를 지정하면 학습 파일의 분할본도 함께 저장합니다. 0이면 분할하지 않습니다.
            </small>
            <div className="curation-stages">
              <section>
                <h3>
                  <ArrowDownToLine size={16} />
                  입력 정제
                </h3>
                {sft ? (
                  <>
                    <Choices
                      label="입력 중복 기준"
                      options={inputLabels}
                      value={value.dedup_input}
                      change={(dedup_input) => patch({ dedup_input })}
                    />
                    <LengthFields
                      name="입력"
                      min={value.min_input_chars}
                      max={value.max_input_chars}
                      change={(min_input_chars, max_input_chars) =>
                        patch({ min_input_chars, max_input_chars })
                      }
                    />
                    <small>
                      길이는 SFT 질문 원문에서 셉니다. 이미지와 순서까지 비교하며, 공백을 정규화해도
                      질문 원문은 보존합니다.
                    </small>
                  </>
                ) : (
                  <small>
                    이미지와 순서, 캡션 조건을 함께 비교합니다. 캡션 입력에는 질문 길이 제한을
                    적용하지 않습니다.
                  </small>
                )}
              </section>
              <section>
                <h3>
                  <ArrowUpFromLine size={16} />
                  출력 정제
                </h3>
                <Choices
                  label="출력 중복 기준"
                  options={outputLabels}
                  value={value.dedup_output}
                  change={(dedup_output) => patch({ dedup_output })}
                />
                <LengthFields
                  name="출력"
                  min={value.min_output_chars}
                  max={value.max_output_chars}
                  change={(min_output_chars, max_output_chars) =>
                    patch({ min_output_chars, max_output_chars })
                  }
                />
                {value.dedup_output === 'off' ? (
                  <small>
                    채택된 생성문의 길이로 학습 파일에 포함할 결과를 고릅니다. 검수 기록은
                    유지합니다.
                  </small>
                ) : (
                  <small>
                    같은 split 안에서 공백을 정규화한 생성문을 비교합니다.{' '}
                    {value.dedup_output === 'text' ? (
                      <strong>이미지나 질문이 달라도 같은 문장이면 첫 결과만 남습니다.</strong>
                    ) : (
                      '이미지와 공개 과제까지 같을 때 첫 결과만 남깁니다.'
                    )}
                  </small>
                )}
              </section>
            </div>
            {issue && (
              <div role="alert" className="red">
                {issue}
              </div>
            )}
          </>
        )}
      </form>
    </Dialog>
  )
}
