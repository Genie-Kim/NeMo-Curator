import { ListFilter, ArrowDownToLine, ArrowUpFromLine } from 'lucide-react'
import { type BatchCuration, type Run, num } from './api'
import './curation.css'

export const engineLabels = { local: '로컬 CPU', nemo: 'NeMo Curator' }
export const inputLabels = { exact: '원문 일치', whitespace: '공백 정규화 후 일치' }
export const outputLabels = {
  off: '중복 유지',
  context: '이미지·과제·문장 일치',
  text: '문장만 일치',
}

function lengthLabel(min: number, max?: number | null) {
  if (min && max) return num(min) + '–' + num(max) + '자'
  if (min) return num(min) + '자 이상'
  return max ? num(max) + '자 이하' : '길이 제한 없음'
}

/** Batch filters surround the sample workflow and never become graph nodes. */
export function CurationSummary({
  settings,
  sft,
  counts,
}: {
  settings?: BatchCuration | null
  sft: boolean
  counts?: Run['curation']
}) {
  if (!settings && !counts) return null
  return (
    <section className="curation-summary" aria-label="배치 정제 요약">
      <div>
        <b>
          <ListFilter size={15} />
          배치 정제
        </b>
        {settings && (
          <span>
            {engineLabels[settings.engine]} · 배치당 {num(settings.batch_size)}건
          </span>
        )}
        {counts && (
          <strong>
            학습 데이터 {num(counts.exported)}건 저장
            {counts.shards > 0 && ' · 샤드 ' + num(counts.shards) + '개'}
          </strong>
        )}
      </div>
      <div>
        <b>
          <ArrowDownToLine size={15} />
          입력 정제
        </b>
        {settings && (
          <span>
            {sft
              ? inputLabels[settings.dedup_input] +
                ' · 질문 ' +
                lengthLabel(settings.min_input_chars, settings.max_input_chars)
              : '이미지 순서와 캡션 조건 비교'}
          </span>
        )}
        {counts && (
          <strong>
            길이 제외 {num(counts.input_filtered)}건 · 중복 {num(counts.input_duplicates)}건
          </strong>
        )}
      </div>
      <div>
        <b>
          <ArrowUpFromLine size={15} />
          출력 정제
        </b>
        {settings && (
          <span>
            {outputLabels[settings.dedup_output]} ·{' '}
            {lengthLabel(settings.min_output_chars, settings.max_output_chars)}
            {settings.shard_rows > 0 && ' · 샤드당 ' + num(settings.shard_rows) + '행'}
          </span>
        )}
        {counts && (
          <strong>
            길이 제외 {num(counts.output_filtered)}건 · 중복 {num(counts.output_duplicates)}건
          </strong>
        )}
      </div>
    </section>
  )
}
