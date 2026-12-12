import { useState, useRef, useEffect } from 'react'
import axios from 'axios'
import {
  BarChart, Bar, XAxis, YAxis, Tooltip,
  ResponsiveContainer, Cell
} from 'recharts'

const API_URL = (import.meta.env.VITE_API_URL || 'http://localhost:8000').replace(/\/$/, '')
const COLORS = ['#1D9E75', '#5DCAA5', '#9FE1CB']
const SEVERITY = {
  HIGH:    { bg: '#FEE2E2', fg: '#991B1B' },
  MEDIUM:  { bg: '#FEF3C7', fg: '#92400E' },
  LOW:     { bg: '#DCFCE7', fg: '#166534' },
  UNKNOWN: { bg: '#E5E7EB', fg: '#374151' },
}

// ── Server banner (cold start / unreachable) ─────────────────────────────────

function ServerBanner({ state }) {
  if (state === 'ready' || state === 'checking') return null
  const waking = state === 'waking'
  return (
    <div style={{
      ...styles.notice,
      background: waking ? '#EFF6FF' : '#FEE2E2',
      borderColor: waking ? '#BFDBFE' : '#FCA5A5',
      color: waking ? '#1E40AF' : '#991B1B',
    }}>
      {waking
        ? '⏳ Waking up the server — free hosting sleeps when idle, this can take up to a minute…'
        : '❌ Cannot reach the API. Locally, start it with: uvicorn api.main:app --port 8000'}
    </div>
  )
}

// ── Demo picker ──────────────────────────────────────────────────────────────

function DemoPicker({ demos, onPick, disabled }) {
  if (!demos.length) return null
  return (
    <div style={styles.card}>
      <h3 style={styles.cardTitle}>Try a live demo</h3>
      <p style={styles.hint}>
        No files needed — these are real pipeline runs on public Kaggle models.
      </p>
      <div style={styles.demoRow}>
        {demos.map(d => (
          <button key={d.job_id}
            style={{ ...styles.demoBtn, opacity: disabled ? 0.5 : 1 }}
            disabled={disabled}
            onClick={() => onPick(d.job_id)}>
            <div style={{ fontWeight: 600, fontSize: 13 }}>{d.label}</div>
            <div style={styles.demoMeta}>
              {d.total_failures} failures · severity {d.severity || 'n/a'}
            </div>
          </button>
        ))}
      </div>
    </div>
  )
}

// ── Agent progress ───────────────────────────────────────────────────────────

function AgentProgress({ status, investigator, counterfactual, report }) {
  if (status === 'idle') return null

  const steps = [
    {
      name: 'Agent 1 — Investigator', icon: '🔍',
      done: !!investigator,
      detail: investigator
        ? `${investigator.total_failures} failures · top: ${investigator.top_features?.[0]?.feature ?? '—'}`
        : 'SHAP analysis',
    },
    {
      name: 'Agent 2 — Counterfactual', icon: '🔄',
      done: !!counterfactual,
      detail: counterfactual
        ? `${counterfactual.found}/${counterfactual.attempted} counterfactuals found`
        : 'Perturbation search',
    },
    {
      name: 'Agent 3 — Reporter', icon: '📄',
      done: !!report, failed: !!report?.error,
      detail: report
        ? (report.error ? 'Failed — see report section' : `Severity ${report.severity}`)
        : 'Gemini report writing',
    },
  ]
  const activeIdx = steps.findIndex(s => !s.done)

  return (
    <div style={styles.card}>
      <h3 style={styles.cardTitle}>Pipeline progress</h3>
      {steps.map((s, i) => {
        const active = status === 'running' && i === activeIdx
        const color = s.failed ? '#DC2626' : s.done ? '#1D9E75' : active ? '#EF9F27' : '#D1D5DB'
        return (
          <div key={i} style={styles.agentRow}>
            <div style={{ ...styles.agentDot, background: color }} />
            <span style={{ fontSize: 16 }}>{s.icon}</span>
            <div style={{ flex: 1 }}>
              <div style={styles.agentName}>{s.name}</div>
              <div style={styles.agentDetail}>{s.detail}</div>
            </div>
            <span style={{ fontSize: 13, color }}>
              {s.failed ? '✗' : s.done ? '✓' : active ? '⏳' : '○'}
            </span>
          </div>
        )
      })}
    </div>
  )
}

// ── Report (Agent 3) ─────────────────────────────────────────────────────────

function ReportView({ report }) {
  if (!report) return null
  if (report.error) {
    return (
      <div style={styles.card}>
        <h3 style={styles.cardTitle}>📄 Agent 3 — Report</h3>
        <p style={{ fontSize: 13, color: '#991B1B' }}>
          The AI summary could not be generated: {report.error}
        </p>
        <p style={styles.hint}>The evidence below (SHAP + counterfactuals) is still valid.</p>
      </div>
    )
  }
  const sev = SEVERITY[report.severity] || SEVERITY.UNKNOWN
  return (
    <div style={styles.card}>
      <div style={styles.reportHeader}>
        <h3 style={{ ...styles.cardTitle, margin: 0 }}>📄 Agent 3 — Failure report</h3>
        <span style={{ ...styles.badge, background: sev.bg, color: sev.fg, fontSize: 12 }}>
          {report.severity}
        </span>
      </div>

      <p style={styles.summary}>{report.executive_summary}</p>

      <h4 style={styles.subTitle}>Root cause</h4>
      <div style={styles.rootBox}>{report.root_cause}</div>

      {report.counterfactual_insight && (
        <>
          <h4 style={styles.subTitle}>Counterfactual insight</h4>
          <p style={styles.para}>{report.counterfactual_insight}</p>
        </>
      )}

      <h4 style={styles.subTitle}>Recommendations</h4>
      <ol style={{ margin: 0, paddingLeft: 20 }}>
        {report.recommendations?.map((r, i) => (
          <li key={i} style={{ ...styles.para, marginBottom: 6 }}>{r}</li>
        ))}
      </ol>

      {typeof report.confidence === 'number' && (
        <p style={styles.hint}>Report confidence: {Math.round(report.confidence * 100)}%</p>
      )}
    </div>
  )
}

// ── Agent 1 results ──────────────────────────────────────────────────────────

function InvestigatorResults({ data }) {
  if (!data || !data.top_features) return null
  const chartData = data.top_features.map(f => ({
    name: f.feature, shap: parseFloat(Number(f.mean_abs_shap).toFixed(4)),
  }))

  return (
    <div style={styles.card}>
      <h3 style={styles.cardTitle}>🔍 Agent 1 — SHAP investigation</h3>
      <div style={styles.statRow}>
        <div style={styles.stat}><div style={styles.statNum}>{data.total_failures}</div>
          <div style={styles.statLabel}>Total failures</div></div>
        <div style={styles.stat}><div style={styles.statNum}>{data.top_features.length}</div>
          <div style={styles.statLabel}>Top features</div></div>
        <div style={styles.stat}><div style={styles.statNum}>{data.failure_patterns?.length ?? 0}</div>
          <div style={styles.statLabel}>Patterns found</div></div>
      </div>

      <h4 style={styles.subTitle}>Top failure-driving features (mean |SHAP|)</h4>
      <ResponsiveContainer width="100%" height={160}>
        <BarChart data={chartData} layout="vertical"
                  margin={{ left: 10, right: 20, top: 4, bottom: 4 }}>
          <XAxis type="number" tick={{ fontSize: 11 }} />
          <YAxis dataKey="name" type="category" tick={{ fontSize: 11 }} width={110} />
          <Tooltip formatter={(v) => v.toFixed(4)} />
          <Bar dataKey="shap" radius={[0, 4, 4, 0]}>
            {chartData.map((_, i) => <Cell key={i} fill={COLORS[i % COLORS.length]} />)}
          </Bar>
        </BarChart>
      </ResponsiveContainer>

      {data.failure_patterns?.length > 0 && (
        <>
          <h4 style={styles.subTitle}>Failure patterns</h4>
          <table style={styles.table}>
            <thead>
              <tr>{['Feature', 'Range', 'Count', 'Rate'].map(h =>
                <th key={h} style={styles.th}>{h}</th>)}</tr>
            </thead>
            <tbody>
              {data.failure_patterns.map((p, i) => (
                <tr key={i}>
                  <td style={styles.td}><code>{p.feature}</code></td>
                  <td style={styles.td}><code>{p.range}</code></td>
                  <td style={styles.td}>{p.failure_count}</td>
                  <td style={styles.td}>
                    <span style={{
                      ...styles.badge,
                      background: p.failure_rate > 0.3 ? '#FEE2E2' : '#DCFCE7',
                      color: p.failure_rate > 0.3 ? '#991B1B' : '#166534',
                    }}>{(p.failure_rate * 100).toFixed(1)}%</span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </>
      )}
    </div>
  )
}

// ── Agent 2 results ──────────────────────────────────────────────────────────

function CounterfactualResults({ data }) {
  if (!data || data.version === 'placeholder') return null
  if (data.error || data.found === 0) {
    return (
      <div style={styles.card}>
        <h3 style={styles.cardTitle}>🔄 Agent 2 — Counterfactual analysis</h3>
        <p style={styles.para}>
          No counterfactuals were found for this set of mispredictions. This can
          happen on heavily imbalanced datasets.
        </p>
      </div>
    )
  }
  const median = data.median_pct_change
  const brittleness = data.brittleness || 'unknown'
  const brittle = brittleness === 'brittle'
  const badgeText = { brittle: '⚠️ Brittle', moderate: 'Moderately robust', robust: '✓ Robust', unknown: 'Robustness unknown' }[brittleness]
  return (
    <div style={styles.card}>
      <h3 style={styles.cardTitle}>🔄 Agent 2 — Counterfactual analysis</h3>
      <div style={styles.statRow}>
        <div style={styles.stat}><div style={styles.statNum}>{data.found}/{data.attempted}</div>
          <div style={styles.statLabel}>CFs found</div></div>
        <div style={styles.stat}><div style={styles.statNum}>{(data.success_rate * 100).toFixed(0)}%</div>
          <div style={styles.statLabel}>Success rate</div></div>
        <div style={styles.stat}><div style={styles.statNum}>{median != null ? `${median}%` : 'n/a'}</div>
          <div style={styles.statLabel}>Median change to flip</div></div>
      </div>

      <span style={{
        ...styles.badge, padding: '6px 12px', marginBottom: 12,
        background: brittle ? '#FEF3C7' : '#DCFCE7',
        color: brittle ? '#92400E' : '#166534',
      }}>
        {badgeText}{median != null ? ` — a median change of ${median}% of a feature's range flips a wrong prediction` : ''}
      </span>

      <h4 style={styles.subTitle}>What would have fixed these predictions?</h4>
      {data.examples.slice(0, 5).map((ex, i) => {
        const feat = ex.features_changed?.[0]
        const delta = ex.delta?.[feat]
        return (
          <div key={i} style={styles.cfBox}>
            <span style={styles.cfFeat}>{feat}</span>{' '}
            {delta > 0 ? 'increased' : 'decreased'} by <strong>{Math.abs(delta).toFixed(2)}</strong>
            {' '}({ex.pct_change}% of range, {ex.original_value?.[feat]?.toFixed(2)} → {ex.counterfactual_value?.[feat]?.toFixed(2)})
          </div>
        )
      })}
    </div>
  )
}

// ── Main app ─────────────────────────────────────────────────────────────────

export default function App() {
  const [serverState, setServerState] = useState('checking') // checking|waking|ready|down
  const [uploadsEnabled, setUploadsEnabled] = useState(true)
  const [demos, setDemos] = useState([])

  const [modelFile, setModelFile] = useState(null)
  const [csvFile, setCsvFile] = useState(null)
  const [modelName, setModelName] = useState('')

  const [status, setStatus] = useState('idle') // idle|uploading|running|loading|complete|failed
  const [jobId, setJobId] = useState(null)
  const [results, setResults] = useState(null)
  const [errorMsg, setErrorMsg] = useState('')
  const [pdfState, setPdfState] = useState('idle') // idle|loading|error
  const pollRef = useRef(null)

  const isBusy = ['uploading', 'running', 'loading'].includes(status)
  const isReady = modelFile && csvFile

  // On load: wake the server, learn feature flags, fetch demo list
  useEffect(() => {
    let cancelled = false
    const wakeTimer = setTimeout(() => {
      if (!cancelled) setServerState(s => (s === 'checking' ? 'waking' : s))
    }, 3000)

    axios.get(`${API_URL}/health`, { timeout: 90000 })
      .then(res => {
        if (cancelled) return
        setServerState('ready')
        setUploadsEnabled(res.data.uploads_enabled !== false)
        return axios.get(`${API_URL}/demo`)
      })
      .then(res => { if (!cancelled && res) setDemos(res.data.demos || []) })
      .catch(() => { if (!cancelled) setServerState('down') })

    return () => { cancelled = true; clearTimeout(wakeTimer) }
  }, [])

  useEffect(() => () => stopPolling(), [])

  function stopPolling() {
    if (pollRef.current) { clearInterval(pollRef.current); pollRef.current = null }
  }

  async function pollResults(id) {
    try {
      const res = await axios.get(`${API_URL}/results/${id}`)
      const data = res.data
      setResults(data)
      if (data.status === 'complete') {
        setStatus('complete'); stopPolling()
      } else if (data.status === 'failed') {
        setStatus('failed'); setErrorMsg(data.error || 'Analysis failed'); stopPolling()
      }
    } catch (e) {
      if (e.response?.status === 404) {
        setStatus('failed')
        setErrorMsg('This job no longer exists — the free server restarts and forgets jobs when idle. Please run it again.')
        stopPolling()
      } else {
        console.error('Poll error:', e)
      }
    }
  }

  async function handleSubmit() {
    if (!isReady) return
    setStatus('uploading'); setErrorMsg(''); setResults(null); setJobId(null); stopPolling()
    try {
      const form = new FormData()
      form.append('model_file', modelFile)
      form.append('csv_file', csvFile)
      form.append('model_name', modelName || modelFile.name.replace('.pkl', ''))
      const res = await axios.post(`${API_URL}/analyze`, form)
      const id = res.data.job_id
      setJobId(id); setStatus('running')
      pollRef.current = setInterval(() => pollResults(id), 2000)
      pollResults(id)
    } catch (e) {
      setStatus('failed')
      setErrorMsg(e.response?.data?.detail || 'Upload failed. Is the API reachable?')
    }
  }

  async function loadDemo(id) {
    stopPolling()
    setStatus('loading'); setErrorMsg(''); setResults(null)
    try {
      const res = await axios.get(`${API_URL}/results/${id}`)
      setResults(res.data); setJobId(id); setStatus('complete')
    } catch {
      setStatus('failed'); setErrorMsg('Could not load the demo.')
    }
  }

  async function downloadPdf() {
    if (!jobId) return
    setPdfState('loading')
    try {
      const res = await axios.get(`${API_URL}/report/${jobId}/pdf`,
        { responseType: 'blob', timeout: 60000 })
      const url = window.URL.createObjectURL(new Blob([res.data], { type: 'application/pdf' }))
      const a = document.createElement('a')
      const safe = (results?.model_name || 'report').replace(/[^a-z0-9]+/gi, '_')
      a.href = url
      a.download = `ai-autopsy-${safe}.pdf`
      document.body.appendChild(a); a.click(); a.remove()
      window.URL.revokeObjectURL(url)
      setPdfState('idle')
    } catch {
      setPdfState('error')
    }
  }

  function handleReset() {
    stopPolling()
    setModelFile(null); setCsvFile(null); setModelName('')
    setStatus('idle'); setJobId(null); setResults(null); setErrorMsg(''); setPdfState('idle')
  }

  return (
    <div style={styles.page}>
      <div style={styles.container}>

        <div style={styles.header}>
          <h1 style={styles.title}>🔬 AI Autopsy</h1>
          <p style={styles.subtitle}>
            Three AI agents investigate why a machine-learning model got predictions wrong
          </p>
        </div>

        <ServerBanner state={serverState} />

        <DemoPicker demos={demos} onPick={loadDemo}
                    disabled={isBusy || serverState !== 'ready'} />

        {uploadsEnabled ? (
          <div style={styles.card}>
            <h3 style={styles.cardTitle}>Analyse your own model</h3>

            <label style={styles.label}>Model file (.pkl)</label>
            <input type="file" accept=".pkl" style={styles.fileInput}
              onChange={e => setModelFile(e.target.files[0])} disabled={isBusy} />
            {modelFile && <p style={styles.fileName}>✓ {modelFile.name}</p>}

            <label style={styles.label}>Mispredictions CSV</label>
            <input type="file" accept=".csv" style={styles.fileInput}
              onChange={e => setCsvFile(e.target.files[0])} disabled={isBusy} />
            {csvFile && <p style={styles.fileName}>✓ {csvFile.name}</p>}

            <label style={styles.label}>Model name (optional)</label>
            <input type="text" style={styles.textInput}
              placeholder="e.g. Credit Card Fraud Detector"
              value={modelName} onChange={e => setModelName(e.target.value)}
              disabled={isBusy} />

            <div style={styles.buttonRow}>
              <button
                style={{ ...styles.button, opacity: (!isReady || isBusy) ? 0.5 : 1,
                         cursor: (!isReady || isBusy) ? 'not-allowed' : 'pointer' }}
                onClick={handleSubmit} disabled={!isReady || isBusy}>
                {status === 'uploading' ? 'Uploading…'
                  : status === 'running' ? 'Analysing…' : 'Run Autopsy ▶'}
              </button>
            </div>
          </div>
        ) : (
          <div style={styles.notice}>
            🔒 Uploading models is disabled on this public demo (pickle files can run code
            when loaded). Use the demos above, or run AI Autopsy locally to analyse your own model.
          </div>
        )}

        {status === 'running' && (
          <p style={styles.statusMsg}>⏳ Pipeline running — results appear as each agent finishes</p>
        )}
        {status === 'loading' && <p style={styles.statusMsg}>Loading demo…</p>}
        {status === 'failed' && (
          <p style={{ ...styles.statusMsg, color: '#991B1B' }}>❌ {errorMsg}</p>
        )}

        {status !== 'idle' && (
          <AgentProgress status={status}
            investigator={results?.investigator}
            counterfactual={results?.counterfactual}
            report={results?.report} />
        )}

        {status === 'complete' && jobId && (
          <div style={styles.actionBar}>
            <div>
              <strong>{results?.model_name}</strong>
              {results?.total_s ? <span style={styles.hint}> · analysed in {results.total_s}s</span> : null}
            </div>
            <div style={{ display: 'flex', gap: 8 }}>
              <button style={{ ...styles.button, opacity: pdfState === 'loading' ? 0.6 : 1 }}
                onClick={downloadPdf} disabled={pdfState === 'loading'}>
                {pdfState === 'loading' ? 'Building PDF…' : '⬇ Download PDF report'}
              </button>
              <button style={styles.resetBtn} onClick={handleReset}>New analysis</button>
            </div>
          </div>
        )}
        {pdfState === 'error' && (
          <p style={{ ...styles.statusMsg, color: '#991B1B' }}>
            ❌ PDF generation failed — please try again.
          </p>
        )}

        <ReportView report={results?.report} />
        <InvestigatorResults data={results?.investigator} />
        <CounterfactualResults data={results?.counterfactual} />

        <p style={{ ...styles.hint, textAlign: 'center', marginTop: 24 }}>
          Built with LangGraph · SHAP · Gemini · FastAPI · React
        </p>
      </div>
    </div>
  )
}

// ── Styles ───────────────────────────────────────────────────────────────────

const styles = {
  page: { minHeight: '100vh', background: '#F3F4F6', padding: '24px 16px',
          fontFamily: '-apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif' },
  container: { maxWidth: 760, margin: '0 auto' },
  header: { marginBottom: 16 },
  title: { fontSize: 26, fontWeight: 700, color: '#111', margin: '0 0 4px' },
  subtitle: { fontSize: 14, color: '#6B7280', margin: 0 },
  notice: { background: '#EFF6FF', border: '1px solid #BFDBFE', borderRadius: 8,
            padding: '10px 14px', fontSize: 13, color: '#1E40AF', marginBottom: 14 },
  card: { background: '#fff', border: '1px solid #E5E7EB', borderRadius: 12,
          padding: '18px 22px', marginBottom: 14 },
  cardTitle: { fontSize: 15, fontWeight: 600, color: '#111', margin: '0 0 12px' },
  hint: { fontSize: 12, color: '#6B7280', margin: '4px 0' },
  para: { fontSize: 13, color: '#374151', margin: '4px 0', lineHeight: 1.5 },
  summary: { fontSize: 14, color: '#111827', lineHeight: 1.55, margin: '12px 0' },
  rootBox: { background: '#F9FAFB', border: '1px solid #E5E7EB', borderRadius: 8,
             padding: '10px 14px', fontSize: 13, color: '#374151', lineHeight: 1.5 },
  reportHeader: { display: 'flex', justifyContent: 'space-between', alignItems: 'center' },
  demoRow: { display: 'flex', gap: 10, flexWrap: 'wrap', marginTop: 8 },
  demoBtn: { flex: '1 1 200px', textAlign: 'left', background: '#F0FDF4',
             border: '1px solid #86EFAC', borderRadius: 8, padding: '10px 14px',
             cursor: 'pointer', color: '#111' },
  demoMeta: { fontSize: 11, color: '#6B7280', marginTop: 2 },
  label: { display: 'block', fontSize: 13, fontWeight: 500, color: '#374151',
           marginBottom: 5, marginTop: 10 },
  fileInput: { display: 'block', width: '100%', fontSize: 13, cursor: 'pointer' },
  textInput: { display: 'block', width: '100%', fontSize: 13, padding: '7px 10px',
               border: '1px solid #D1D5DB', borderRadius: 6, outline: 'none', color: '#111' },
  fileName: { fontSize: 12, color: '#1D9E75', margin: '3px 0 0' },
  buttonRow: { display: 'flex', gap: 10, marginTop: 18 },
  button: { background: '#1D9E75', color: '#fff', border: 'none', borderRadius: 8,
            padding: '10px 18px', fontSize: 14, fontWeight: 500, cursor: 'pointer' },
  resetBtn: { background: 'none', color: '#6B7280', border: '1px solid #D1D5DB',
              borderRadius: 8, padding: '10px 16px', fontSize: 14, cursor: 'pointer' },
  actionBar: { display: 'flex', justifyContent: 'space-between', alignItems: 'center',
               flexWrap: 'wrap', gap: 10, background: '#fff', border: '1px solid #E5E7EB',
               borderRadius: 12, padding: '12px 18px', marginBottom: 14, fontSize: 14 },
  statusMsg: { fontSize: 13, color: '#6B7280', margin: '0 0 12px' },
  agentRow: { display: 'flex', alignItems: 'center', gap: 10, padding: '8px 0',
              borderBottom: '1px solid #F3F4F6' },
  agentDot: { width: 8, height: 8, borderRadius: '50%', flexShrink: 0 },
  agentName: { fontSize: 13, fontWeight: 500, color: '#111' },
  agentDetail: { fontSize: 11, color: '#9CA3AF', marginTop: 1 },
  statRow: { display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 10, marginBottom: 16 },
  stat: { background: '#F9FAFB', borderRadius: 8, padding: 10, textAlign: 'center' },
  statNum: { fontSize: 20, fontWeight: 600, color: '#111' },
  statLabel: { fontSize: 11, color: '#6B7280', marginTop: 2 },
  subTitle: { fontSize: 13, fontWeight: 600, color: '#374151', margin: '14px 0 6px' },
  table: { width: '100%', borderCollapse: 'collapse', fontSize: 12 },
  th: { textAlign: 'left', padding: '7px 10px', background: '#F9FAFB', color: '#6B7280',
        fontWeight: 500, borderBottom: '1px solid #E5E7EB' },
  td: { padding: '7px 10px', color: '#374151', borderBottom: '1px solid #F3F4F6' },
  badge: { display: 'inline-block', padding: '2px 10px', borderRadius: 20,
           fontSize: 11, fontWeight: 600 },
  cfBox: { background: '#F0FDF4', borderLeft: '3px solid #1D9E75',
           borderRadius: '0 6px 6px 0', padding: '8px 12px', margin: '5px 0',
           fontSize: 13, color: '#374151' },
  cfFeat: { fontWeight: 600, color: '#1D9E75' },
}
