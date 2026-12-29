import {
  useEffect,
  useMemo,
  useState,
  type FormEvent,
  type KeyboardEvent,
} from 'react'
import './App.css'

const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL ||
  'https://ai-powered-customer-intelligence.onrender.com'
).replace(/\/+$/, '')

type PageName =
  | 'Overview'
  | 'Analyze message'
  | 'Knowledge base'
  | 'History & API'
  | 'Assistant'

type Health = { status: string; classifier: string }

type HistoryItem = {
  id: number
  created_at: string | null
  message: string
  category: string | null
  category_confidence?: number | null
  sentiment: string | null
  sentiment_score?: number | null
  priority: string | null
  response_text: string | null
  rag_answer?: string | null
  endpoint?: string | null
}

type HistoryData = {
  summary: {
    total: number
    by_category: Record<string, number>
    by_sentiment: Record<string, number>
    by_priority: Record<string, number>
  }
  items: HistoryItem[]
}

type Analysis = {
  message: string
  classification: {
    category: string
    confidence: number
    probabilities?: Record<string, number>
    model_name: string
  }
  sentiment: {
    label: string
    score: number
    scores?: Record<string, number>
    model?: string
    source?: string
  }
  priority: {
    priority: string
    score?: number
    explanation: string
    signals: string[]
  }
  extraction: Record<string, string | null>
  response: {
    response: string
    provider?: string
    model?: string
    static_response?: string | null
    dynamic_response?: string | null
    dynamic_error?: string | null
    action_plan: string[]
    missing_information: string[]
    human_review_required?: boolean
    grounding_status?: string | null
    policy_points?: { source: string; excerpt: string; similarity: number }[]
  } | null
  customer_profile?: Record<string, string | number | null> | null
  record_id: number | null
}

type AssistantReply = {
  answer: string
  mode: string
  sources: string[]
  dynamic_error?: string | null
}

type RagContext = {
  text?: string
  source?: string
  chunk?: number
  similarity?: number
}

type RagReply = {
  answer: string
  sources: string[]
  contexts: RagContext[]
  provider?: string
}

const SAMPLE_MESSAGES: { label: string; text: string }[] = [
  {
    label: 'Refund + Order ID',
    text: 'Hi, I am Alex Chen. Order ORD-77821 for NovaHome Hub charged $189.00 on 2024-12-01. I still have not received it. Please refund. Email alex.chen@example.com',
  },
  {
    label: 'Fraud / Critical',
    text: 'URGENT: Someone made an unauthorized charge on my card and I suspect fraud. Account ID CUST-8890. Please lock access immediately.',
  },
  {
    label: 'Account Access',
    text: 'I cannot log into my account after resetting my password. Can you help me regain access?',
  },
  {
    label: 'Positive Feedback',
    text: 'Your support team resolved my issue in minutes today. Really appreciate the great service!',
  },
]

const SAMPLE_RAG_QUESTIONS = [
  'How many days do I have to request a refund for unused items?',
  'What is the standard delivery time after dispatch?',
  'Can I cancel an order after it has been dispatched?',
  'What warranty does AuraPulse Headphones include?',
]

const API_ENDPOINTS = [
  { method: 'GET', path: '/health', purpose: 'Service and classifier model readiness' },
  { method: 'POST', path: '/analyze', purpose: 'Full pipeline (Classification, Sentiment, Priority, Extraction, RAG & SQLite)' },
  { method: 'POST', path: '/classify', purpose: '7-class Linear SVM category classification' },
  { method: 'POST', path: '/sentiment', purpose: 'RoBERTa sentiment scores (+ sklearn fallback)' },
  { method: 'POST', path: '/extract', purpose: 'Regex + spaCy structured JSON extraction' },
  { method: 'POST', path: '/generate-response', purpose: 'Grounded response draft + action plan' },
  { method: 'POST', path: '/rag/query', purpose: 'ChromaDB semantic search & cited policy answer' },
  { method: 'POST', path: '/rag/upload', purpose: 'Upload and index PDF or TXT policy documents' },
  { method: 'GET', path: '/history', purpose: 'Persisted SQLite history & KPI summaries' },
  { method: 'POST', path: '/assistant', purpose: 'Unified assistant routing analytics, RAG, or analysis' },
]

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(`${API_BASE_URL}${path}`, init)
  } catch {
    throw new Error(
      `The browser could not reach the API at ${API_BASE_URL}. Check that Render has a Live deployment and that CORS allows this Vercel origin.`,
    )
  }

  if (!response.ok) {
    const body: unknown = await response.json().catch(() => null)
    const detail =
      typeof body === 'object' && body !== null && 'detail' in body
        ? String(body.detail)
        : `Request failed (${response.status})`
    throw new Error(detail)
  }
  return response.json() as Promise<T>
}

async function timedRequest<T>(path: string, init?: RequestInit): Promise<{ data: T; ms: number }> {
  const start = performance.now()
  const data = await request<T>(path, init)
  return { data, ms: Math.round(performance.now() - start) }
}

function handleEnterSubmit(
  event: KeyboardEvent<HTMLTextAreaElement>,
  disabled: boolean,
) {
  if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
    event.preventDefault()
    if (!disabled) {
      event.currentTarget.form?.requestSubmit()
    }
  }
}

function downloadText(filename: string, content: string, mime = 'text/plain;charset=utf-8') {
  const blob = new Blob([content], { type: mime })
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  link.click()
  URL.revokeObjectURL(url)
}

function App() {
  const [page, setPage] = useState<PageName>('Overview')
  const [health, setHealth] = useState<Health | null>(null)
  const [healthError, setHealthError] = useState('')
  const [history, setHistory] = useState<HistoryData | null>(null)
  const [historyError, setHistoryError] = useState('')

  // Module 1-4 Workbench state
  const [message, setMessage] = useState('')
  const [analysis, setAnalysis] = useState<Analysis | null>(null)
  const [analyzing, setAnalyzing] = useState(false)
  const [analysisMs, setAnalysisMs] = useState<number | null>(null)
  const [copiedKey, setCopiedKey] = useState('')

  // Module 5 RAG state
  const [question, setQuestion] = useState('')
  const [topK, setTopK] = useState(4)
  const [ragReply, setRagReply] = useState<RagReply | null>(null)
  const [ragMs, setRagMs] = useState<number | null>(null)
  const [uploadMessage, setUploadMessage] = useState('')
  const [uploadError, setUploadError] = useState('')

  // Module 6 History filters
  const [searchText, setSearchText] = useState('')
  const [catFilter, setCatFilter] = useState('')
  const [sentFilter, setSentFilter] = useState('')
  const [prioFilter, setPrioFilter] = useState('')

  // Unified Assistant state
  const [assistantPrompt, setAssistantPrompt] = useState('')
  const [assistantReply, setAssistantReply] = useState<AssistantReply | null>(null)
  const [assistantMs, setAssistantMs] = useState<number | null>(null)
  const [busy, setBusy] = useState(false)

  async function refreshDashboard() {
    try {
      setHealth(await request<Health>('/health'))
      setHealthError('')
    } catch (error) {
      setHealth(null)
      setHealthError(error instanceof Error ? error.message : 'API health check failed.')
    }

    try {
      setHistory(await request<HistoryData>('/history?limit=200'))
      setHistoryError('')
    } catch (error) {
      setHistoryError(error instanceof Error ? error.message : 'Could not load history.')
    }
  }

  useEffect(() => {
    let active = true
    void Promise.allSettled([
      request<Health>('/health'),
      request<HistoryData>('/history?limit=200'),
    ]).then(([healthResult, historyResult]) => {
      if (!active) return
      if (healthResult.status === 'fulfilled') {
        setHealth(healthResult.value)
        setHealthError('')
      } else {
        setHealth(null)
        setHealthError(
          healthResult.reason instanceof Error
            ? healthResult.reason.message
            : 'API health check failed.',
        )
      }
      if (historyResult.status === 'fulfilled') {
        setHistory(historyResult.value)
        setHistoryError('')
      } else {
        setHistoryError(
          historyResult.reason instanceof Error
            ? historyResult.reason.message
            : 'Could not load history.',
        )
      }
    })
    return () => {
      active = false
    }
  }, [])

  function copyValue(key: string, value: string) {
    void navigator.clipboard.writeText(value)
    setCopiedKey(key)
    window.setTimeout(() => setCopiedKey(''), 1800)
  }

  async function submitAnalysis(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!message.trim()) return
    setAnalyzing(true)
    setAnalysis(null)
    setAnalysisMs(null)
    try {
      const { data: result, ms } = await timedRequest<Analysis>('/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message, generate_response: true }),
      })
      setAnalysis(result)
      setAnalysisMs(ms)
      void refreshDashboard()
    } catch (error) {
      setAnalysis({
        message: error instanceof Error ? error.message : 'Analysis failed.',
        classification: { category: '', confidence: 0, model_name: '' },
        sentiment: { label: '', score: 0 },
        priority: { priority: '', explanation: '', signals: [] },
        extraction: {},
        response: null,
        record_id: null,
      })
    } finally {
      setAnalyzing(false)
    }
  }

  async function submitRagQuestion(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!question.trim()) return
    setBusy(true)
    setRagReply(null)
    setRagMs(null)
    setUploadError('')
    try {
      const { data, ms } = await timedRequest<RagReply>('/rag/query', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question, top_k: topK }),
      })
      setRagReply(data)
      setRagMs(ms)
      void refreshDashboard()
    } catch (error) {
      setUploadError(error instanceof Error ? error.message : 'Knowledge query failed.')
    } finally {
      setBusy(false)
    }
  }

  async function uploadDocument(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const form = event.currentTarget
    const file = new FormData(form).get('file') as File | null
    if (!file || file.size === 0) {
      setUploadError('Choose a PDF or TXT file to upload.')
      return
    }
    setBusy(true)
    setUploadError('')
    setUploadMessage('')
    try {
      const body = new FormData()
      body.append('file', file)
      const result = await request<{ filename: string; chunks: number }>('/rag/upload', {
        method: 'POST',
        body,
      })
      setUploadMessage(`${result.filename} indexed successfully (${result.chunks} chunks).`)
      form.reset()
    } catch (error) {
      setUploadError(error instanceof Error ? error.message : 'Document upload failed.')
    } finally {
      setBusy(false)
    }
  }

  async function submitAssistant(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!assistantPrompt.trim()) return
    setBusy(true)
    setAssistantReply(null)
    setAssistantMs(null)
    setUploadError('')
    try {
      const { data, ms } = await timedRequest<AssistantReply>('/assistant', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: assistantPrompt }),
      })
      setAssistantReply(data)
      setAssistantMs(ms)
      void refreshDashboard()
    } catch (error) {
      setUploadError(error instanceof Error ? error.message : 'Assistant request failed.')
    } finally {
      setBusy(false)
    }
  }

  const summary = history?.summary
  const backendAvailable = health?.status.toLowerCase() === 'ok'
  const classifierAvailable = health?.classifier.toLowerCase() === 'ready'
  const positiveCount =
    (summary?.by_sentiment?.positive ?? 0) + (summary?.by_sentiment?.Positive ?? 0)
  const negativeCount =
    (summary?.by_sentiment?.negative ?? 0) + (summary?.by_sentiment?.Negative ?? 0)
  const urgentCount =
    (summary?.by_priority?.High ?? 0) + (summary?.by_priority?.Critical ?? 0)
  const totalSentiment = Object.values(summary?.by_sentiment ?? {}).reduce((a, b) => a + b, 0)
  const positivePct = totalSentiment
    ? `${Math.round((positiveCount / totalSentiment) * 100)}%`
    : '0%'

  const filteredItems = useMemo(() => {
    const items = history?.items ?? []
    const q = searchText.trim().toLowerCase()
    return items.filter((item) => {
      if (catFilter && item.category !== catFilter) return false
      if (sentFilter && item.sentiment?.toLowerCase() !== sentFilter) return false
      if (prioFilter && item.priority !== prioFilter) return false
      if (q && !item.message.toLowerCase().includes(q)) return false
      return true
    })
  }, [history?.items, searchText, catFilter, sentFilter, prioFilter])

  const confidenceBins = useMemo(() => {
    const bins = [
      { label: '<50%', count: 0, color: '#e57b83' },
      { label: '50–70%', count: 0, color: '#f0a75c' },
      { label: '70–85%', count: 0, color: '#65acd9' },
      { label: '85–100%', count: 0, color: '#39aa81' },
    ]
    for (const item of history?.items ?? []) {
      const c = item.category_confidence
      if (c === null || c === undefined) continue
      if (c < 0.5) bins[0].count += 1
      else if (c < 0.7) bins[1].count += 1
      else if (c < 0.85) bins[2].count += 1
      else bins[3].count += 1
    }
    return bins
  }, [history?.items])

  const endpointCounts = useMemo(() => {
    const map: Record<string, number> = {}
    for (const item of history?.items ?? []) {
      const ep = item.endpoint || 'analyze'
      map[ep] = (map[ep] ?? 0) + 1
    }
    return map
  }, [history?.items])

  const menu: { name: PageName; symbol: string }[] = [
    { name: 'Overview', symbol: '◫' },
    { name: 'Analyze message', symbol: '✳' },
    { name: 'Knowledge base', symbol: '▤' },
    { name: 'History & API', symbol: '▦' },
    { name: 'Assistant', symbol: '◌' },
  ]

  const modules: { num: string; title: string; desc: string; target: PageName }[] = [
    {
      num: 'CLASSIFICATION',
      title: 'Message Classification',
      desc: 'TF-IDF + Linear SVM (96.23% accuracy, 0.9569 macro-F1) across 7 categories.',
      target: 'Analyze message',
    },
    {
      num: 'SENTIMENT & RISK',
      title: 'Sentiment & Priority',
      desc: 'Pretrained RoBERTa sentiment + transparent 4-tier rule engine.',
      target: 'Analyze message',
    },
    {
      num: 'ENTITY EXTRACTION',
      title: 'Information Extraction',
      desc: 'Hybrid Regex + spaCy NER returning validated Pydantic JSON (null if missing).',
      target: 'Analyze message',
    },
    {
      num: 'RESPONSE ENGINE',
      title: 'Context-Aware Response',
      desc: 'Policy-grounded replies with action plans, missing info, and escalation flags.',
      target: 'Analyze message',
    },
    {
      num: 'POLICY RAG',
      title: 'Knowledge Assistant (RAG)',
      desc: 'PyPDF + MiniLM embeddings + ChromaDB cosine search with source citations.',
      target: 'Knowledge base',
    },
    {
      num: 'API & ANALYTICS',
      title: 'Backend REST API',
      desc: '10 FastAPI endpoints, SQLite persistence, Swagger UI, and live analytics.',
      target: 'History & API',
    },
  ]

  function exportCsv() {
    const header = ['id', 'created_at', 'endpoint', 'category', 'confidence', 'sentiment', 'priority', 'message']
    const rows = filteredItems.map((item) =>
      [
        item.id,
        item.created_at ?? '',
        item.endpoint ?? '',
        item.category ?? '',
        item.category_confidence != null ? item.category_confidence.toFixed(3) : '',
        item.sentiment ?? '',
        item.priority ?? '',
        `"${(item.message || '').replaceAll('"', '""').replaceAll('\n', ' ')}"`,
      ].join(','),
    )
    downloadText('customer_intelligence_history.csv', [header.join(','), ...rows].join('\n'), 'text/csv;charset=utf-8')
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <a
          className="brand"
          href="#"
          onClick={(e) => {
            e.preventDefault()
            setPage('Overview')
          }}
        >
          <span className="brand-mark">C</span>
          <span>
            Customer<span className="brand-light">IQ</span>
          </span>
        </a>
        <p className="nav-caption">WORKSPACE</p>
        <nav aria-label="Main navigation">
          {menu.map((item) => (
            <button
              className={`nav-item ${page === item.name ? 'active' : ''}`}
              key={item.name}
              onClick={() => setPage(item.name)}
              type="button"
            >
              <span className="nav-symbol">{item.symbol}</span>
              {item.name}
            </button>
          ))}
        </nav>
        <div className="sidebar-bottom">
          <div className={`connection ${health ? 'online' : 'offline'}`}>
            <span className="status-dot" />
            <span>{health ? 'API connected' : 'API unavailable'}</span>
          </div>
          <a
            className="api-link"
            href={`${API_BASE_URL}/docs`}
            target="_blank"
            rel="noreferrer"
          >
            API documentation <span>↗</span>
          </a>
        </div>
      </aside>

      <main className="main-area">
        <header className="topbar">
          <div className="breadcrumbs">
            Workspace <span>/</span> {page}
          </div>
          <div className="topbar-right">
            <span className="api-address">{new URL(API_BASE_URL).host}</span>
            <button
              className="refresh-button"
              onClick={() => void refreshDashboard()}
              type="button"
            >
              ↻ <span>Refresh</span>
            </button>
            <span className="avatar">A</span>
          </div>
        </header>

        <div className="content">
          {(healthError || historyError) && (
            <div className="alert error-alert" role="alert">
              <strong>
                {healthError ? 'Backend unavailable' : 'Could not load history data'}
              </strong>
              <span>{healthError || historyError}</span>
              {healthError && (
                <>
                  <span>
                    A Render 502 or “no-deploy” response means the backend has no healthy active deployment.
                    CORS changes cannot repair an offline service.
                  </span>
                  <a
                    className="health-check-link"
                    href={`${API_BASE_URL}/health`}
                    target="_blank"
                    rel="noreferrer"
                  >
                    Check backend health ↗
                  </a>
                </>
              )}
            </div>
          )}

          {page === 'Overview' && (
            <>
              <div className="page-heading">
                <div>
                  <p className="eyebrow">ENTERPRISE CUSTOMER INTELLIGENCE</p>
                  <h1>Overview</h1>
                  <p className="subtitle">
                    Live analytics across all 6 AI/ML modules powered by FastAPI and SQLite.
                  </p>
                </div>
                <button
                  className="primary-button"
                  onClick={() => setPage('Analyze message')}
                  type="button"
                >
                  <span>＋</span> Analyze a message
                </button>
              </div>

              <section className="stat-grid" aria-label="Key metrics">
                <StatCard label="Total analyzed" value={summary?.total ?? '—'} icon="◫" accent="violet" />
                <StatCard label="Active categories" value={Object.keys(summary?.by_category ?? {}).length || '—'} icon="▦" accent="blue" />
                <StatCard label="High + critical" value={urgentCount} icon="↗" accent="orange" />
                <StatCard label="Positive share" value={positivePct} icon="⌣" accent="green" />
              </section>

              <div className="overview-grid">
                <section className="panel distribution-panel">
                  <div className="panel-heading">
                    <div>
                      <h2>Message categories</h2>
                      <p>Distribution across analyzed customer tickets</p>
                    </div>
                    <span className="tiny-label">ALL TIME</span>
                  </div>
                  {summary && Object.keys(summary.by_category).length > 0 ? (
                    <div className="category-list">
                      {Object.entries(summary.by_category)
                        .sort((a, b) => b[1] - a[1])
                        .slice(0, 7)
                        .map(([name, count], index) => {
                          const totalCat = Object.values(summary.by_category).reduce((a, b) => a + b, 0) || 1
                          const pct = Math.round((count / totalCat) * 100)
                          return (
                            <div className="category-row" key={name}>
                              <div className="category-label">
                                <span className={`category-dot dot-${index % 5}`} />
                                {name}
                                <b>
                                  {count} ({pct}%)
                                </b>
                              </div>
                              <div className="bar-track">
                                <span
                                  className={`bar-fill fill-${index % 5}`}
                                  style={{ width: `${Math.max(4, (count / totalCat) * 100)}%` }}
                                />
                              </div>
                            </div>
                          )
                        })}
                    </div>
                  ) : (
                    <EmptyState text="Your category breakdown will appear after the first message is analyzed." />
                  )}
                </section>

                <section className="panel recent-panel">
                  <div className="panel-heading">
                    <div>
                      <h2>Recent activity</h2>
                      <p>Latest persisted customer records</p>
                    </div>
                    <button
                      className="text-button"
                      onClick={() => setPage('History & API')}
                      type="button"
                    >
                      View all <span>→</span>
                    </button>
                  </div>
                  {historyError ? (
                    <EmptyState text={historyError} />
                  ) : history?.items.length ? (
                    <div className="activity-list">
                      {history.items.slice(0, 6).map((item) => (
                        <div className="activity-item" key={item.id}>
                          <span className="activity-icon">
                            {item.priority === 'Critical' || item.priority === 'High' ? '!' : '↗'}
                          </span>
                          <div className="activity-copy">
                            <strong>{item.category || (item.endpoint === 'rag_query' ? 'RAG Policy Query' : 'Customer message')}</strong>
                            <p>{item.message}</p>
                          </div>
                          <span className={`pill ${tone(item.priority)}`}>{item.priority || 'RAG'}</span>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <EmptyState text="No recent analyses yet. Submit a message to get started." />
                  )}
                </section>
              </div>

              <div className="charts-row">
                <section className="panel">
                  <div className="panel-heading">
                    <div>
                      <h2>Sentiment distribution</h2>
                      <p>Pretrained RoBERTa classifications</p>
                    </div>
                    <span className="tiny-label">DONUT</span>
                  </div>
                  <DonutChart
                    segments={[
                      { label: 'Negative', value: negativeCount, color: '#e56b78' },
                      {
                        label: 'Neutral',
                        value: (summary?.by_sentiment?.neutral ?? 0) + (summary?.by_sentiment?.Neutral ?? 0),
                        color: '#65acd9',
                      },
                      { label: 'Positive', value: positiveCount, color: '#39aa81' },
                    ]}
                  />
                </section>

                <section className="panel">
                  <div className="panel-heading">
                    <div>
                      <h2>Priority breakdown</h2>
                      <p>4-level rule-based escalation engine</p>
                    </div>
                    <span className="tiny-label">COUNTS</span>
                  </div>
                  <VerticalBarChart
                    bars={[
                      { label: 'Low', value: summary?.by_priority?.Low ?? 0, color: '#39aa81' },
                      { label: 'Medium', value: summary?.by_priority?.Medium ?? 0, color: '#746be0' },
                      { label: 'High', value: summary?.by_priority?.High ?? 0, color: '#f0a75c' },
                      { label: 'Critical', value: summary?.by_priority?.Critical ?? 0, color: '#e56b78' },
                    ]}
                  />
                </section>

                <section className="panel">
                  <div className="panel-heading">
                    <div>
                      <h2>Classifier confidence</h2>
                      <p>Linear SVM probability distribution</p>
                    </div>
                    <span className="tiny-label">HISTOGRAM</span>
                  </div>
                  <VerticalBarChart
                    bars={confidenceBins.map((b) => ({
                      label: b.label,
                      value: b.count,
                      color: b.color,
                    }))}
                  />
                </section>
              </div>

              <section className="panel" style={{ marginTop: 16 }}>
                <div className="panel-heading">
                  <div>
                    <h2>Core platform capabilities</h2>
                    <p>Click any capability to open its live workspace</p>
                  </div>
                  <span className="tiny-label">
                    {healthError
                      ? 'BACKEND OFFLINE'
                      : !health
                        ? 'CHECKING BACKEND'
                        : classifierAvailable
                          ? 'API + CLASSIFIER ONLINE'
                          : 'CLASSIFIER MISSING'}
                  </span>
                </div>
                <div className="modules-grid">
                  {modules.map((mod) => (
                    <button
                      className="module-card"
                      key={mod.num}
                      type="button"
                      onClick={() => setPage(mod.target)}
                    >
                      <div className="module-top">
                        <span className="module-num">{mod.num}</span>
                        <span
                          className={`module-status ${
                            healthError ||
                            (mod.num === 'CLASSIFICATION' &&
                              health &&
                              !classifierAvailable)
                              ? 'unavailable'
                              : !health
                                ? 'pending'
                                : ''
                          }`}
                        >
                          {healthError
                            ? '● Offline'
                            : !health
                              ? '● Checking'
                              : mod.num === 'CLASSIFICATION'
                                ? classifierAvailable
                                  ? '● Model ready'
                                  : '● Model missing'
                                : backendAvailable
                                  ? '● API online'
                                  : '● API unavailable'}
                        </span>
                      </div>
                      <strong>{mod.title}</strong>
                      <p>{mod.desc}</p>
                    </button>
                  ))}
                </div>
              </section>

              {Object.keys(endpointCounts).length > 0 && (
                <section className="panel" style={{ marginTop: 16 }}>
                  <div className="panel-heading">
                    <div>
                      <h2>Endpoint usage</h2>
                      <p>Persisted records grouped by FastAPI route</p>
                    </div>
                    <span className="tiny-label">API TELEMETRY</span>
                  </div>
                  <div className="detail-actions">
                    {Object.entries(endpointCounts).map(([ep, count]) => (
                      <span className="source-chip" key={ep}>
                        /{ep}: <strong>{count}</strong>
                      </span>
                    ))}
                  </div>
                </section>
              )}
            </>
          )}

          {page === 'Analyze message' && (
            <>
              <PageTitle
                eyebrow="INTELLIGENCE WORKBENCH"
                title="Analyze a message"
                subtitle="Classify, detect sentiment & priority, extract structured entities, and draft a grounded reply."
              />
              <section className="panel form-panel">
                <div className="preset-row">
                  <span>Try sample:</span>
                  {SAMPLE_MESSAGES.map((sample) => (
                    <button
                      className="preset-chip"
                      key={sample.label}
                      type="button"
                      onClick={() => setMessage(sample.text)}
                    >
                      {sample.label}
                    </button>
                  ))}
                </div>
                <form onSubmit={submitAnalysis}>
                  <label htmlFor="customer-message">Customer message</label>
                  <textarea
                    id="customer-message"
                    value={message}
                    onChange={(event) => setMessage(event.target.value)}
                    onKeyDown={(e) => handleEnterSubmit(e, analyzing || !message.trim())}
                    placeholder="Paste a customer support message here and press Enter..."
                    required
                    minLength={1}
                    maxLength={8000}
                  />
                  <div className="form-footer">
                    <span className="kbd-hint">
                      <kbd>Enter</kbd> to analyze · <kbd>Shift</kbd>+<kbd>Enter</kbd> new line · {message.length}/8000
                    </span>
                    <button
                      className="primary-button"
                      disabled={analyzing || !message.trim()}
                      type="submit"
                    >
                      {analyzing ? 'Analyzing…' : '✳  Analyze message'}
                    </button>
                  </div>
                </form>
              </section>
              {analysis &&
                (analysis.classification.category ? (
                  <AnalysisResult
                    analysis={analysis}
                    copiedKey={copiedKey}
                    latencyMs={analysisMs}
                    onCopy={copyValue}
                  />
                ) : (
                  <div className="alert error-alert" role="alert">
                    {analysis.message}
                  </div>
                ))}
            </>
          )}

          {page === 'Knowledge base' && (
            <>
              <PageTitle
                eyebrow="RAG & DOCUMENT LIBRARY"
                title="Knowledge base"
                subtitle="Ask policy questions grounded strictly in indexed documents using ChromaDB and MiniLM embeddings."
              />
              {uploadError && (
                <div className="alert error-alert" role="alert">
                  {uploadError}
                </div>
              )}
              <div className="knowledge-grid">
                <section className="panel">
                  <div className="panel-heading">
                    <div>
                      <h2>Ask a policy question</h2>
                      <p>Press Enter to search and retrieve cited excerpts.</p>
                    </div>
                    <span className="panel-icon">⌕</span>
                  </div>
                  <div className="preset-row">
                    {SAMPLE_RAG_QUESTIONS.map((q) => (
                      <button
                        className="preset-chip"
                        key={q}
                        type="button"
                        onClick={() => setQuestion(q)}
                      >
                        {q.length > 34 ? `${q.slice(0, 34)}…` : q}
                      </button>
                    ))}
                  </div>
                  <form className="stack-form" onSubmit={submitRagQuestion}>
                    <label htmlFor="policy-question">Your question</label>
                    <textarea
                      id="policy-question"
                      value={question}
                      onChange={(event) => setQuestion(event.target.value)}
                      onKeyDown={(e) => handleEnterSubmit(e, busy || !question.trim())}
                      placeholder="What is the refund policy for a delayed order?"
                      required
                      maxLength={4000}
                    />
                    <div className="form-footer">
                      <span className="kbd-hint">
                        <kbd>Enter</kbd> to search · Top-K:
                        <select
                          value={topK}
                          onChange={(e) => setTopK(Number(e.target.value))}
                          style={{ marginLeft: 4, borderRadius: 5, border: '1px solid #e6e5f0', padding: '2px 5px', fontSize: 10 }}
                        >
                          {[2, 3, 4, 6].map((k) => (
                            <option key={k} value={k}>
                              {k}
                            </option>
                          ))}
                        </select>
                      </span>
                      <button
                        className="primary-button"
                        disabled={busy || !question.trim()}
                        type="submit"
                      >
                        {busy ? 'Searching…' : 'Search knowledge base →'}
                      </button>
                    </div>
                  </form>
                  {ragReply && (
                    <div className="answer-card">
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
                        <p className="eyebrow" style={{ margin: 0 }}>GROUNDED POLICY ANSWER</p>
                        {ragMs !== null && <span className="latency-pill">⚡ {ragMs} ms</span>}
                      </div>
                      <p>{ragReply.answer}</p>
                      {ragReply.sources.length > 0 && (
                        <div className="source-list">
                          <strong>Sources</strong>
                          {ragReply.sources.map((source) => (
                            <span className="source-chip" key={source}>
                              {source}
                            </span>
                          ))}
                        </div>
                      )}
                      {ragReply.contexts.length > 0 && (
                        <div>
                          {ragReply.contexts.slice(0, 3).map((ctx, i) => (
                            <div className="context-card" key={`${ctx.source}-${ctx.chunk}-${i}`}>
                              <div className="context-head">
                                <span>
                                  {ctx.source ?? 'document'} · chunk #{ctx.chunk ?? i}
                                </span>
                                <span>
                                  {Math.round(Math.max(0, ctx.similarity ?? 0) * 100)}% match
                                </span>
                              </div>
                              <div className="bar-track">
                                <span
                                  className="bar-fill"
                                  style={{
                                    width: `${Math.min(100, Math.max(4, (ctx.similarity ?? 0) * 100))}%`,
                                  }}
                                />
                              </div>
                              <p>{(ctx.text ?? '').slice(0, 260)}{(ctx.text ?? '').length > 260 ? '…' : ''}</p>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  )}
                </section>

                <section className="panel">
                  <div className="panel-heading">
                    <div>
                      <h2>Add a document</h2>
                      <p>Upload a PDF or plain text file to index immediately into ChromaDB.</p>
                    </div>
                    <span className="panel-icon">＋</span>
                  </div>
                  <form className="stack-form" onSubmit={uploadDocument}>
                    <label className="upload-zone" htmlFor="knowledge-file">
                      <span className="upload-icon">↑</span>
                      <strong>Choose a document</strong>
                      <span>PDF or TXT</span>
                      <input
                        id="knowledge-file"
                        name="file"
                        type="file"
                        accept=".pdf,.txt,application/pdf,text/plain"
                        required
                      />
                    </label>
                    <button className="secondary-button" disabled={busy} type="submit">
                      {busy ? 'Uploading…' : 'Upload and index'}
                    </button>
                  </form>
                  {uploadMessage && (
                    <p className="success-message" role="status">
                      ✓ {uploadMessage}
                    </p>
                  )}
                  <div className="answer-card" style={{ marginTop: 18 }}>
                    <p className="eyebrow">INDEXED DEMO POLICIES</p>
                    <div className="source-list" style={{ borderTop: 0, paddingTop: 4, marginTop: 0 }}>
                      {[
                        'refund_policy.pdf',
                        'delivery_policy.pdf',
                        'payment_policy.pdf',
                        'cancellation_policy.pdf',
                        'product_information.pdf',
                        'customer_faq.pdf',
                      ].map((doc) => (
                        <span className="source-chip" key={doc}>
                          📄 {doc}
                        </span>
                      ))}
                    </div>
                  </div>
                </section>
              </div>
            </>
          )}

          {page === 'History & API' && (
            <>
              <PageTitle
                eyebrow="SQLITE AUDIT LOG & FASTAPI"
                title="History & API Explorer"
                subtitle="Filter persisted customer analyses, export CSV, and inspect all live REST endpoints."
              />

              <section className="panel" style={{ marginBottom: 16 }}>
                <div className="panel-heading">
                  <div>
                    <h2>Analysis history ({filteredItems.length} records)</h2>
                    <p>Real rows loaded from SQLite via GET /history</p>
                  </div>
                  <button className="secondary-button" type="button" onClick={exportCsv}>
                    ↓ Export CSV
                  </button>
                </div>

                <div className="filter-bar">
                  <input
                    type="search"
                    placeholder="Search message text..."
                    value={searchText}
                    onChange={(e) => setSearchText(e.target.value)}
                  />
                  <select value={catFilter} onChange={(e) => setCatFilter(e.target.value)}>
                    <option value="">All categories</option>
                    {Object.keys(summary?.by_category ?? {}).map((cat) => (
                      <option key={cat} value={cat}>
                        {cat}
                      </option>
                    ))}
                  </select>
                  <select value={sentFilter} onChange={(e) => setSentFilter(e.target.value)}>
                    <option value="">All sentiments</option>
                    <option value="positive">Positive</option>
                    <option value="neutral">Neutral</option>
                    <option value="negative">Negative</option>
                  </select>
                  <select value={prioFilter} onChange={(e) => setPrioFilter(e.target.value)}>
                    <option value="">All priorities</option>
                    <option value="Low">Low</option>
                    <option value="Medium">Medium</option>
                    <option value="High">High</option>
                    <option value="Critical">Critical</option>
                  </select>
                </div>

                {filteredItems.length ? (
                  <div className="table-wrap">
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>ID</th>
                          <th>Endpoint</th>
                          <th>Category</th>
                          <th>Sentiment</th>
                          <th>Priority</th>
                          <th>Message</th>
                        </tr>
                      </thead>
                      <tbody>
                        {filteredItems.slice(0, 50).map((item) => (
                          <tr key={item.id}>
                            <td>#{item.id}</td>
                            <td>
                              <span className="signal-chip">{item.endpoint || 'analyze'}</span>
                            </td>
                            <td>{item.category || '—'}</td>
                            <td>{item.sentiment ? item.sentiment : '—'}</td>
                            <td>
                              {item.priority ? (
                                <span className={`pill ${tone(item.priority)}`}>
                                  {item.priority}
                                </span>
                              ) : (
                                '—'
                              )}
                            </td>
                            <td className="msg-cell" title={item.message}>
                              {item.message}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ) : (
                  <EmptyState text="No matching records found for the current filters." />
                )}
              </section>

              <section className="panel">
                <div className="panel-heading">
                  <div>
                    <h2>REST API reference</h2>
                    <p>FastAPI service with Pydantic validation and automatic Swagger docs</p>
                  </div>
                  <a
                    className="primary-button"
                    style={{ textDecoration: 'none' }}
                    href={`${API_BASE_URL}/docs`}
                    target="_blank"
                    rel="noreferrer"
                  >
                    Open Swagger ↗
                  </a>
                </div>
                <div className="table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Method</th>
                        <th>Endpoint</th>
                        <th>Purpose</th>
                      </tr>
                    </thead>
                    <tbody>
                      {API_ENDPOINTS.map((ep) => (
                        <tr key={ep.path}>
                          <td>
                            <span
                              className={`method-pill ${
                                ep.method === 'GET' ? 'method-get' : 'method-post'
                              }`}
                            >
                              {ep.method}
                            </span>
                          </td>
                          <td>
                            <code>{ep.path}</code>
                          </td>
                          <td>{ep.purpose}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>
            </>
          )}

          {page === 'Assistant' && (
            <>
              <PageTitle
                eyebrow="UNIFIED SUPPORT ASSISTANT"
                title="Ask your assistant"
                subtitle="Get live workspace analytics, grounded policy answers, or analyze a customer ticket."
              />
              {uploadError && (
                <div className="alert error-alert" role="alert">
                  {uploadError}
                </div>
              )}
              <section className="panel assistant-panel">
                <form className="assistant-form" onSubmit={submitAssistant}>
                  <label htmlFor="assistant-prompt">What would you like help with?</label>
                  <textarea
                    id="assistant-prompt"
                    value={assistantPrompt}
                    onChange={(event) => setAssistantPrompt(event.target.value)}
                    onKeyDown={(e) => handleEnterSubmit(e, busy || !assistantPrompt.trim())}
                    placeholder="Ask about your support history, a policy, or paste a customer message..."
                    required
                    maxLength={4000}
                  />
                  <div className="form-footer" style={{ marginTop: 0 }}>
                    <span className="kbd-hint">
                      <kbd>Enter</kbd> to send · <kbd>Shift</kbd>+<kbd>Enter</kbd> new line
                    </span>
                    <button
                      className="primary-button"
                      disabled={busy || !assistantPrompt.trim()}
                      type="submit"
                    >
                      {busy ? 'Thinking…' : 'Send message →'}
                    </button>
                  </div>
                </form>
                {assistantReply && (
                  <div className="answer-card assistant-answer">
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
                      <p className="eyebrow" style={{ margin: 0 }}>
                        {assistantReply.mode.replaceAll('_', ' ').toUpperCase()}
                      </p>
                      {assistantMs !== null && <span className="latency-pill">⚡ {assistantMs} ms</span>}
                    </div>
                    <p>{assistantReply.answer}</p>
                    {assistantReply.sources.length > 0 && (
                      <div className="source-list">
                        <strong>Sources</strong>
                        {assistantReply.sources.map((source) => (
                          <span className="source-chip" key={source}>
                            {source}
                          </span>
                        ))}
                      </div>
                    )}
                    {assistantReply.dynamic_error && (
                      <p className="muted-note">{assistantReply.dynamic_error}</p>
                    )}
                  </div>
                )}
                <div className="suggestions">
                  <span>Try asking</span>
                  <button
                    onClick={() =>
                      setAssistantPrompt('Give me an overview summary of the history and analytics')
                    }
                    type="button"
                  >
                    Summarize support history
                  </button>
                  <button
                    onClick={() => setAssistantPrompt('How many days do I have to request a refund?')}
                    type="button"
                  >
                    Refund policy window
                  </button>
                  <button
                    onClick={() =>
                      setAssistantPrompt('My order ORD-55410 charged $99.00 has not arrived. Please refund.')
                    }
                    type="button"
                  >
                    Analyze a refund ticket
                  </button>
                </div>
              </section>
            </>
          )}

          <footer className="page-footer">
            <span>Customer Intelligence · ImpactVibes AI/ML Assessment</span>
            <span>
              API {health?.status ?? 'not connected'} · Classifier{' '}
              {health?.classifier ?? 'unknown'}
            </span>
          </footer>
        </div>
      </main>
    </div>
  )
}

function StatCard({
  label,
  value,
  icon,
  accent,
}: {
  label: string
  value: string | number
  icon: string
  accent: string
}) {
  return (
    <article className="stat-card">
      <span className={`stat-icon ${accent}`}>{icon}</span>
      <div>
        <p>{label}</p>
        <strong>{value}</strong>
      </div>
      <span className="stat-arrow">↗</span>
    </article>
  )
}

function PageTitle({
  eyebrow,
  title,
  subtitle,
}: {
  eyebrow: string
  title: string
  subtitle: string
}) {
  return (
    <div className="page-heading">
      <div>
        <p className="eyebrow">{eyebrow}</p>
        <h1>{title}</h1>
        <p className="subtitle">{subtitle}</p>
      </div>
    </div>
  )
}

function EmptyState({ text }: { text: string }) {
  return (
    <div className="empty-state">
      <span>◌</span>
      <p>{text}</p>
    </div>
  )
}

function DonutChart({
  segments,
}: {
  segments: { label: string; value: number; color: string }[]
}) {
  const total = segments.reduce((sum, s) => sum + s.value, 0)
  if (total === 0) {
    return <EmptyState text="No sentiment data yet." />
  }
  const radius = 50
  const circumference = 2 * Math.PI * radius
  const chartSegments = segments.map((segment, index) => {
    const previousValue = segments
      .slice(0, index)
      .reduce((sum, item) => sum + item.value, 0)
    return {
      segment,
      length: (segment.value / total) * circumference,
      dashOffset: -(previousValue / total) * circumference,
    }
  })

  return (
    <div className="donut-wrap">
      <svg className="donut-svg" viewBox="0 0 120 120" role="img" aria-label="Sentiment donut chart">
        <circle cx="60" cy="60" r={radius} fill="none" stroke="#f0eff5" strokeWidth="14" />
        {chartSegments.map(({ segment, length, dashOffset }) => (
          segment.value > 0 ? (
            <circle
              key={segment.label}
              cx="60"
              cy="60"
              r={radius}
              fill="none"
              stroke={segment.color}
              strokeWidth="14"
              strokeDasharray={`${length} ${circumference - length}`}
              strokeDashoffset={dashOffset}
              transform="rotate(-90 60 60)"
            />
          ) : null
        ))}
        <text x="60" y="58" textAnchor="middle" className="donut-center-val">
          {total}
        </text>
        <text x="60" y="72" textAnchor="middle" className="donut-center-lbl">
          scored
        </text>
      </svg>
      <div className="donut-legend">
        {segments.map((seg) => (
          <div className="legend-row" key={seg.label}>
            <span className="legend-swatch" style={{ background: seg.color }} />
            <span>{seg.label}</span>
            <b>{seg.value}</b>
            <span className="legend-pct">{Math.round((seg.value / total) * 100)}%</span>
          </div>
        ))}
      </div>
    </div>
  )
}

function VerticalBarChart({
  bars,
}: {
  bars: { label: string; value: number; color: string }[]
}) {
  const maxVal = Math.max(...bars.map((b) => b.value), 1)
  if (bars.every((b) => b.value === 0)) {
    return <EmptyState text="No distribution data yet." />
  }
  return (
    <div>
      <div className="vbar-chart">
        {bars.map((b) => (
          <div className="vbar-col" key={b.label}>
            <span className="vbar-val">{b.value}</span>
            <div
              className="vbar-fill"
              style={{
                height: `${Math.max(6, (b.value / maxVal) * 100)}%`,
                background: b.color,
              }}
              title={`${b.label}: ${b.value}`}
            />
          </div>
        ))}
      </div>
      <div style={{ display: 'flex', justifyContent: 'space-around' }}>
        {bars.map((b) => (
          <span className="vbar-lbl" key={b.label} style={{ flex: 1 }}>
            {b.label}
          </span>
        ))}
      </div>
    </div>
  )
}

function AnalysisResult({
  analysis,
  copiedKey,
  latencyMs,
  onCopy,
}: {
  analysis: Analysis
  copiedKey: string
  latencyMs: number | null
  onCopy: (key: string, value: string) => void
}) {
  const response = analysis.response
  const replyText = response?.dynamic_response || response?.static_response || response?.response || ''
  const probs = Object.entries(analysis.classification.probabilities ?? {}).sort(
    (a, b) => b[1] - a[1],
  )
  const sentScores = Object.entries(analysis.sentiment.scores ?? {})

  return (
    <div className="results">
      <section className="result-grid">
        <article className="result-card">
          <span className="result-icon violet">▦</span>
          <p>Classification</p>
          <strong>{analysis.classification.category}</strong>
          <small>
            {Math.round(analysis.classification.confidence * 100)}% confidence ·{' '}
            {analysis.classification.model_name}
          </small>
        </article>
        <article className="result-card">
          <span className="result-icon blue">⌣</span>
          <p>Sentiment</p>
          <strong style={{ textTransform: 'capitalize' }}>
            {analysis.sentiment.label}
          </strong>
          <small>
            Score {analysis.sentiment.score.toFixed(2)} · {analysis.sentiment.source || 'transformer'}
          </small>
        </article>
        <article className="result-card">
          <span className="result-icon orange">↗</span>
          <p>Priority</p>
          <strong>
            <span className={`pill ${tone(analysis.priority.priority)}`}>
              {analysis.priority.priority}
            </span>
          </strong>
          <small>{analysis.priority.explanation}</small>
          {analysis.priority.signals.length > 0 && (
            <div className="signal-list">
              {analysis.priority.signals.map((sig) => (
                <span className="signal-chip" key={sig}>
                  {sig}
                </span>
              ))}
            </div>
          )}
        </article>
      </section>

      {(probs.length > 0 || sentScores.length > 0) && (
        <div className="two-col">
          <section className="panel">
            <div className="panel-heading" style={{ marginBottom: 8 }}>
              <div>
                <h2>Category probabilities</h2>
                <p>Full 7-class probability distribution</p>
              </div>
              <span className="tiny-label">LINEAR SVM</span>
            </div>
            <div className="prob-list">
              {probs.map(([cls, p]) => (
                <div className="prob-row" key={cls}>
                  <div className="prob-head">
                    <span>{cls}</span>
                    <b>{(p * 100).toFixed(1)}%</b>
                  </div>
                  <div className="bar-track">
                    <span
                      className="bar-fill"
                      style={{ width: `${Math.max(2, p * 100)}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>
          </section>

          <section className="panel">
            <div className="panel-heading" style={{ marginBottom: 8 }}>
              <div>
                <h2>Sentiment confidence</h2>
                <p>Per-label probabilities from transformer model</p>
              </div>
              <span className="tiny-label">ROBERTA</span>
            </div>
            <div className="prob-list">
              {sentScores.map(([lbl, sc]) => (
                <div className="prob-row" key={lbl}>
                  <div className="prob-head">
                    <span style={{ textTransform: 'capitalize' }}>{lbl}</span>
                    <b>{(sc * 100).toFixed(1)}%</b>
                  </div>
                  <div className="bar-track">
                    <span
                      className="bar-fill"
                      style={{
                        width: `${Math.max(2, sc * 100)}%`,
                        background:
                          lbl === 'positive'
                            ? '#39aa81'
                            : lbl === 'negative'
                              ? '#e56b78'
                              : '#65acd9',
                      }}
                    />
                  </div>
                </div>
              ))}
            </div>
          </section>
        </div>
      )}

      <section className="panel result-detail">
        <div className="panel-heading">
          <div>
            <h2>Grounded response & Agent Copilot</h2>
            <p>Policy-aware customer reply draft with automated triage guidance.</p>
          </div>
          <span
            className={`review-banner ${
              response?.human_review_required ? 'review-warn' : 'review-ok'
            }`}
          >
            {response?.human_review_required ? '⚠ Human review recommended' : '✓ Ready to send'}
          </span>
        </div>
        {response ? (
          <>
            <div className="response-text">{replyText}</div>
            <div className="detail-actions">
              <button
                className="secondary-button"
                type="button"
                onClick={() => onCopy('reply', replyText)}
              >
                {copiedKey === 'reply' ? '✓ Copied reply' : 'Copy reply'}
              </button>
              <button
                className="secondary-button"
                type="button"
                onClick={() => downloadText('customer_reply_draft.txt', replyText)}
              >
                ↓ Download .txt
              </button>
              <span className="source-chip">Record #{analysis.record_id ?? '—'}</span>
              {latencyMs !== null && <span className="latency-pill">⚡ {latencyMs} ms</span>}
              {response.grounding_status && (
                <span className="source-chip">{response.grounding_status}</span>
              )}
            </div>
            {response.missing_information.length > 0 && (
              <p className="muted-note">
                Information to confirm: {response.missing_information.join(', ')}
              </p>
            )}
            {response.action_plan.length > 0 && (
              <div className="action-list">
                <strong>Recommended next steps</strong>
                {response.action_plan.map((item) => (
                  <span key={item}>✓ {item}</span>
                ))}
              </div>
            )}
          </>
        ) : (
          <EmptyState text="The analysis completed without a generated response." />
        )}
      </section>

      <section className="panel extraction-panel">
        <div className="panel-heading">
          <div>
            <h2>Extracted details</h2>
            <p>Structured entities validated with Pydantic (null when absent).</p>
          </div>
          <button
            className="secondary-button"
            type="button"
            onClick={() => onCopy('json', JSON.stringify(analysis.extraction, null, 2))}
          >
            {copiedKey === 'json' ? '✓ Copied JSON' : 'Copy JSON'}
          </button>
        </div>
        <div className="entity-grid">
          {Object.entries(analysis.extraction).map(([key, value]) => (
            <div className="entity" key={key}>
              <span>{key.replaceAll('_', ' ')}</span>
              <strong>{value || 'Not found'}</strong>
            </div>
          ))}
        </div>
      </section>
    </div>
  )
}

function tone(value: string | null | undefined) {
  switch (value?.toLowerCase()) {
    case 'critical':
    case 'high':
      return 'pill-high'
    case 'medium':
      return 'pill-medium'
    case 'low':
    case 'positive':
      return 'pill-low'
    default:
      return 'pill-neutral'
  }
}

export default App
