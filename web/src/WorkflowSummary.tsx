import { label, type Workflow } from './api'
import { branches, branchName, path } from './workflow'
import { Notice } from './ui'

/** Review nodes certify the candidate at their input, never a later rewrite. */
export function WorkflowSummary({
  graph,
  reference,
}: {
  graph?: Workflow | null
  reference?: boolean
}) {
  if (!graph) return null
  return (
    <div className="graph-summary">
      {branches.map((branch) => {
        const ids = path(graph, branch)
        if (!ids.length) return null
        const last = ids.reduce((at, id, i) => (id.startsWith('rewrite-') ? i : at), 0)
        const final = ids.slice(last + 1)
        const missing = []
        if (
          !final.some(
            (id) => id.startsWith('review-') || id === 'judge_solution' || id === 'judge_caption',
          )
        )
          missing.push('이미지 기반 모델 검수')
        if (branch === 'caption' && reference && !final.includes('judge_conditions'))
          missing.push('조건 검수')
        return (
          <section key={branch}>
            <b>{branchName(branch)}</b>
            <p>{ids.map(label).join(' → ')}</p>
            {!!missing.length && (
              <Notice>
                최종 문장에는 {missing.join(' 및 ')} 단계가 없습니다. 필요하면 마지막 생성 또는
                다듬기 뒤에 추가하세요.
              </Notice>
            )}
          </section>
        )
      })}
    </div>
  )
}
