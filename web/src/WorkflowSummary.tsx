import { label, type Workflow } from './api'
import { branches, branchName, path } from './workflow'
import { contract } from './registry'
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
        const last = ids.reduce((at, id, i) => (contract(id)?.outputs_text ? i : at), 0)
        const final = ids.slice(last + 1)
        const missing = []
        if (!final.some((id) => contract(id)?.kind === 'review'))
          missing.push('이미지 기반 모델 검수')
        if (
          branch === 'caption' &&
          reference &&
          !final.some((id) => contract(id)?.kind === 'conditions')
        )
          missing.push('조건 검수')
        return (
          <section key={branch}>
            <b>{branchName(branch)}</b>
            <p>{ids.map(label).join(' → ')}</p>
            {!!missing.length && (
              <Notice>
                최종 문장에는 {missing.join(' 및 ')} 단계가 없습니다. 운영 실행에는 문장을
                마지막으로 생성하거나 수정한 노드 뒤에 해당 검수를 추가하세요.
              </Notice>
            )}
          </section>
        )
      })}
    </div>
  )
}
