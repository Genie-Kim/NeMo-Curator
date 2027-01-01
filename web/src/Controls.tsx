import { registry } from './registry'
import { useState, type FormEvent } from 'react'
import { Play, Square, RotateCw } from 'lucide-react'
import {
  type Dataset,
  type Run,
  api,
  datasetUrl,
  pageUrl,
  framework,
  busy,
  enc,
  useData,
} from './api'
import { type Recipe } from './editor-api'
import { WorkflowSummary } from './WorkflowSummary'
import { RolloutSummary } from './Rollouts'
import { CurationSummary } from './Curation'
import { costHint } from './rollout'
import { Dialog, Notice, Select } from './ui'

export type Action = { type: 'start' | 'stop' | 'resume'; dataset?: string; run?: Run }
function defaultName() {
  const d = new Date()
  return (
    'run-' +
    new Date(d.getTime() - d.getTimezoneOffset() * 60000)
      .toISOString()
      .slice(0, 19)
      .replaceAll(/[-:T]/g, '')
  )
}
export function Controls({
  action,
  datasets,
  close,
  refresh,
  demo,
}: {
  action: Action
  datasets: Dataset[]
  close: () => void
  refresh: () => void
  demo: boolean
}) {
  const available = datasets.filter((ds) => ds.config && !ds.runs.some(busy))
  const [id, setId] = useState(action.dataset || available[0]?.name)
  const ds = datasets.find((d) => d.name === id)
  const { type, run } = action,
    stopping = type === 'stop',
    resume = type === 'resume'
  const [name, setName] = useState(run?.name || defaultName)
  const [pending, setPending] = useState(false)
  const [error, setError] = useState('')
  const [selected, setSelected] = useState('')
  const version = selected || ds?.active || ''
  const override = type === 'start' && !!ds && version !== ds.active
  const recipe = useData<Recipe>(override ? datasetUrl(id) + '/recipe?version=' + enc(version) : '')
  const config = resume ? run?.config || ds?.config : override ? recipe.data?.settings : ds?.config
  const graph = config?.pipeline.workflow ?? recipe.data?.default_workflow
  const teachers = graph?.nodes.filter((n) => registry.nodes[n.op]?.role === 'teacher') ?? []
  const models = new Set(
    teachers.map(
      (n) => n.model?.model || config?.pipeline.node_models?.[n.id]?.model || config?.teacher.model,
    ),
  )
  const title = stopping ? '생성 중지' : resume ? '생성 재개' : '생성 시작'
  const Icon = stopping ? Square : resume ? RotateCw : Play
  const submit = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault()
    if (pending || (!stopping && (!config || ds?.backend_issue))) return
    const data = new FormData(e.currentTarget)
    const options = stopping
      ? { name }
      : {
          name,
          resume,
          workers: Number(data.get('workers')),
          ...(!resume && {
            version: data.get('version'),
            profile: data.get('profile') || null,
            limit: Number(data.get('limit')) || null,
          }),
        }
    try {
      setPending(true)
      await api(datasetUrl(id) + (stopping ? '/stop' : '/start'), options)
      refresh()
      if (!stopping) location.hash = pageUrl(id, name)
      close()
    } catch (e) {
      setError((e as Error).message)
      setPending(false)
    }
  }
  return (
    <Dialog
      title={title}
      close={() => {
        if (!pending) close()
      }}
    >
      <form onSubmit={submit}>
        {type === 'start' ? (
          <label>
            데이터셋
            <Select
              value={id}
              onChange={(e) => {
                setId(e.target.value)
                setSelected('')
              }}
              required
            >
              {datasets
                .filter((d) => d.name === id || available.includes(d))
                .map((d) => (
                  <option key={d.name}>{d.name}</option>
                ))}
            </Select>
          </label>
        ) : (
          <p>
            <b>{id}</b> · {name}
          </p>
        )}
        {stopping ? (
          <Notice>
            새 작업 배정을 멈추고 요청 중인 응답을 기다립니다. 저장한 체크포인트에서 나중에 재개할
            수 있습니다.
          </Notice>
        ) : (
          ds?.config && (
            <div key={id} className="fields">
              <p className="muted">
                {framework(ds.config.pipeline.backend)} ·{' '}
                {config ? [...models].join(' / ') : '불러오는 중…'}
                {graph && ' · 노드 ' + graph.nodes.length + '개'}
              </p>
              {ds.backend_issue && <Notice error>{ds.backend_issue}</Notice>}
              {recipe.error && <Notice error>{recipe.error}</Notice>}
              {(override
                ? recipe.data?.quality_mode
                : (run?.config || ds.config).pipeline.quality_mode) === 'experiment' && (
                <Notice>실험 모드입니다. 검수 기록만 저장하고 학습용 JSONL은 비워 둡니다.</Notice>
              )}
              <WorkflowSummary
                graph={graph}
                reference={
                  (override
                    ? recipe.data?.task.conditioning
                    : (run?.config || ds.config).pipeline.conditioning) === 'reference'
                }
              />
              <RolloutSummary ranges={config?.pipeline.rollouts} />
              <CurationSummary
                settings={config?.pipeline.curation}
                sft={override ? !!recipe.data?.task.sft : (run?.config || ds.config).pipeline.sft}
              />
              {!resume && graph && <small>{costHint(graph, config?.pipeline.rollouts)}</small>}
              {resume ? (
                <Notice>
                  대기 및 실패 작업만 다시 실행합니다. 원래 실행의 입력과 프롬프트 설정이 일치해야
                  합니다.
                </Notice>
              ) : (
                <label>
                  실행 이름
                  <input
                    value={name}
                    maxLength={80}
                    pattern="[\p{L}\p{N}_\-][\p{L}\p{N}_.\-]*"
                    title="공백 없이 한글, 영문, 숫자, 하이픈, 밑줄을 사용하세요."
                    required
                    onChange={(e) => setName(e.target.value)}
                  />
                </label>
              )}
              <div className="pair">
                <label>
                  동시 작업 수
                  <input
                    type="number"
                    name="workers"
                    key={version + (config ? '-ready' : '')}
                    defaultValue={run?.workers || config?.pipeline.workers}
                    min={1}
                    max={128}
                    required
                  />
                </label>
                {!resume && (
                  <label>
                    입력 샘플 수<input type="number" name="limit" min={1} placeholder="전체" />
                  </label>
                )}
              </div>
              {!resume && (
                <div className="pair">
                  <label>
                    파이프라인 버전
                    <Select
                      name="version"
                      value={version}
                      onChange={(e) => setSelected(e.target.value)}
                    >
                      {ds.versions.map((v) => (
                        <option value={v} key={v}>
                          {v}
                          {v === ds.active ? ' (활성)' : ''}
                        </option>
                      ))}
                    </Select>
                  </label>
                  <label>
                    출력 프로필
                    <Select
                      key={version}
                      name="profile"
                      disabled={!config?.pipeline.profiles?.length}
                    >
                      <option value="">
                        {config?.pipeline.profiles?.length ? '샘플별 자동 선택' : '사용 안 함'}
                      </option>
                      {config?.pipeline.profiles?.map((p) => (
                        <option key={p.name}>{p.name}</option>
                      ))}
                    </Select>
                  </label>
                </div>
              )}
              {!resume && (
                <Notice>
                  {demo
                    ? '데모 모드에서 저장된 Luna 응답을 재생합니다.'
                    : 'train.jsonl을 처리합니다. 연결한 모델에 따라 API 비용이 발생할 수 있습니다.'}
                </Notice>
              )}
            </div>
          )
        )}
        {error && <Notice error>{error}</Notice>}
        <footer>
          <button type="button" disabled={pending} onClick={close}>
            취소
          </button>
          <button
            className={stopping ? 'danger' : 'primary'}
            type="submit"
            disabled={pending || (!stopping && (!config || !!ds?.backend_issue))}
          >
            <Icon size={15} />
            {pending ? '요청 중…' : title}
          </button>
        </footer>
      </form>
    </Dialog>
  )
}
