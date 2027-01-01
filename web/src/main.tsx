import { installRegistry, type Registry } from './registry'
import { useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import {
  LayoutDashboard,
  PanelLeft,
  History,
  ChevronRight,
  BookOpen,
  RefreshCw,
  Moon,
  Sun,
  Server,
  Menu,
} from 'lucide-react'
import { api, busy, pageUrl, type Overview, useData, date } from './api'
import { Mark, Glyph, Dialog, Notice, Wait } from './ui'
import { Dashboard } from './Dashboard'
import { Workspace } from './Workspace'
import { Controls, type Action } from './Controls'
import 'pretendard/dist/web/variable/pretendardvariable.css'
import './style.css'
import './graph.css'
import './editor.css'
import './workflow.css'

function Help({ close }: { close: () => void }) {
  return (
    <Dialog title="사용 가이드" close={close}>
      <h3>1. 데이터셋을 준비하세요</h3>
      <p>
        풀이와 캡션은 각각 별도 데이터셋으로 만드세요. 데이터셋마다 data/train.jsonl과 이미지,
        pipeline.toml의 모델 설정을 확인하세요.
      </p>
      <pre>vlm-curator dataset init datasets/math --kind sft</pre>
      <pre>vlm-curator dataset init datasets/photos --kind caption</pre>
      <h3>2. 생성을 시작하세요</h3>
      <p>
        데이터셋별로 파이프라인 버전과 동시 작업 수를 정합니다. 이미지가 1장이든 2장이든 샘플마다
        파이프라인을 한 번 실행합니다. 롤아웃 설정에서 최대 두 구간을 지정하면 해당 구간만 반복하고
        루브릭 점수가 가장 높은 후보 하나를 다음 단계에 전달합니다.
      </p>
      <h3>3. 진행 상황을 확인하세요</h3>
      <p>
        파이프라인의 노드를 클릭하면 단계별 설정이 열립니다. 노드를 드래그하거나 확대할 수 있습니다.
        샘플 및 결과에서 이미지, 생성 문장과 검수 내역을 비교하고 타임라인에서 단계별 실행 순서를
        추적하세요.
      </p>
      <h3>4. 한 샘플로 변경 사항을 비교하세요</h3>
      <p>
        파이프라인 편집에서 노드별 프롬프트와 설정을 바꿀 수 있습니다. 샘플 테스트로 비교한 뒤 새
        버전을 저장하고, 버전 관리에서 다음 실행의 기본값을 변경하세요.
      </p>
      <h3>5. 중지하고 재개하세요</h3>
      <p>
        이 서비스에서 시작한 실행은 생성 중지로 멈출 수 있습니다. 처리 중인 요청을 마친 뒤 저장하며
        재개 시 대기 및 실패 작업을 다시 처리합니다. CLI 실행은 해당 터미널에서 중지하세요.
      </p>
      <Notice>
        채택률은 검수 완료 건 중 통과한 비율입니다. 모델의 검수에는 오류가 있을 수 있으므로 학습
        전에 결과를 직접 확인하세요.
      </Notice>
    </Dialog>
  )
}
function decodePart(value: string) {
  try {
    return decodeURIComponent(value)
  } catch {
    return value
  }
}
function App() {
  const [hash, route] = useState(location.hash)
  const [dark, toggle] = useState(localStorage.theme === 'dark')
  const [collapsed, collapse] = useState(false)
  const [show, menu] = useState(false)
  const [action, act] = useState<Action>()
  const [help, guide] = useState(false)
  const [revision, rev] = useState(0)
  const refresh = () => rev((x) => x + 1)
  const { data, error, time } = useData<Overview>('/api/overview', 3000, revision)
  useEffect(() => {
    const change = () => {
      route(location.hash)
      menu(false)
      act(undefined)
      guide(false)
      scrollTo(0, 0)
    }
    const visible = () => {
      if (!document.hidden) refresh()
    }
    window.addEventListener('hashchange', change)
    document.addEventListener('visibilitychange', visible)
    return () => {
      window.removeEventListener('hashchange', change)
      document.removeEventListener('visibilitychange', visible)
    }
  }, [])
  useEffect(() => {
    localStorage.theme = document.documentElement.dataset.theme = dark ? 'dark' : 'light'
  }, [dark])
  const [, page, id = '', tab = 'flow', runName = '', filter = ''] = hash.split('/')
  const detail = page === 'dataset' && id,
    history = page === 'history'
  const name = detail ? decodePart(id) : ''
  const title = name || (history ? '실행 기록' : '대시보드')
  useEffect(() => {
    document.title = title + ' · VLM Curator'
  }, [title])
  return (
    <div className={`layout ${collapsed ? 'collapsed' : ''} ${show ? 'open' : ''}`}>
      {show && <button aria-label="메뉴 닫기" className="cover" onClick={() => menu(false)} />}
      <aside>
        <a className="brand" href="#/">
          <Mark />
          VLM Curator
        </a>
        <nav className="nav-main">
          <a href="#/" className={!history && !detail ? 'on' : ''}>
            <LayoutDashboard />
            대시보드
          </a>
          <a href="#/history" className={history ? 'on' : ''}>
            <History />
            실행 기록
          </a>
        </nav>
        <div className="nav-label between">
          데이터셋 <small>{data?.datasets.length || 0}</small>
        </div>
        <nav className="nav-list">
          {data?.datasets.map((d) => (
            <a
              href={pageUrl(d.name)}
              className={name === d.name ? 'on' : ''}
              key={d.name}
              onClick={() => menu(false)}
            >
              <Glyph kind={d.kind} small />
              <span title={d.name}>{d.name}</span>
              {d.runs.some(busy) && <i className="dot" />}
            </a>
          ))}
        </nav>
        <div className="bottom">
          <button
            className="bare"
            onClick={() => {
              guide(true)
              menu(false)
            }}
          >
            <BookOpen />
            사용 가이드
          </button>
          <div className="server">
            <Server size={18} />
            <div>
              <b>{data?.demo ? 'Luna 로컬 데모' : 'VLM Curator'}</b>
              <small>
                {data?.demo ? '저장된 응답 재생' : data?.read_only ? '읽기 전용' : '모니터링 서버'}
              </small>
            </div>
            <i className={'dot ' + (error ? 'failed' : 'accepted')} />
          </div>
        </div>
      </aside>
      <div className="view">
        <header className="top between">
          <div className="actions">
            <button
              className="bare toggle"
              aria-label="사이드바 전환"
              onClick={() => collapse(!collapsed)}
            >
              <PanelLeft />
            </button>
            <button className="bare mobile" aria-label="메뉴" onClick={() => menu(true)}>
              <Menu />
            </button>
            <i />
            <a href="#/" className="crumb">
              워크스페이스
            </a>
            <ChevronRight size={14} className="crumb" />
            {name && (
              <>
                <a className="crumb" href="#/">
                  데이터셋
                </a>
                <ChevronRight size={14} className="crumb" />
              </>
            )}
            <strong>{title}</strong>
          </div>
          <div className="actions">
            {data?.read_only && <span className="pill">읽기 전용</span>}
            <span className="live" title="3초마다 자동 갱신">
              <i className={'dot ' + (error ? 'failed' : 'accepted')} />
              {error ? '연결 끊김' : '실시간'}
              <span>{time && date(time / 1000, true)}</span>
            </span>
            <button className="bare" onClick={refresh} title="새로고침" aria-label="새로고침">
              <RefreshCw key={revision} className={revision ? 'turn' : ''} />
            </button>
            <i />
            <button
              className="bare"
              onClick={() => toggle(!dark)}
              title="테마 전환"
              aria-label="테마 전환"
            >
              {dark ? <Sun /> : <Moon />}
            </button>
          </div>
        </header>
        <main>
          {error && <Notice error>서버에 연결할 수 없습니다. 자동으로 재연결합니다.</Notice>}
          {!data ? (
            error ? null : (
              <Wait />
            )
          ) : detail ? (
            <Workspace
              filter={filter}
              key={hash}
              id={name}
              tab={tab}
              runName={decodePart(runName)}
              action={data.read_only || error ? undefined : act}
              refresh={refresh}
              demo={data.demo}
              revision={revision}
            />
          ) : (
            <Dashboard
              key={page}
              history={history}
              datasets={data.datasets}
              launch={data.read_only || error ? undefined : () => act({ type: 'start' })}
            />
          )}
        </main>
      </div>
      {action && data && (
        <Controls
          action={action}
          datasets={data.datasets}
          demo={data.demo}
          refresh={refresh}
          close={() => act(undefined)}
        />
      )}
      {help && <Help close={() => guide(false)} />}
    </div>
  )
}
const root = createRoot(document.getElementById('root')!)
async function start() {
  try {
    installRegistry(await api<Registry>('/api/registry'))
    root.render(<App />)
  } catch {
    root.render(
      <Notice error>
        노드 목록을 불러오지 못했습니다. <button onClick={start}>다시 시도</button>
      </Notice>,
    )
  }
}
void start()
