import { useEffect, useMemo, useState } from "react";
import "./App.css";

const API_BASE =
  import.meta.env.VITE_API_BASE ?? (import.meta.env.DEV ? "http://127.0.0.1:5001" : "");

const emptySettings = {
  sequence_length: 30,
  sequence_stride: 15,
  frame_stride: 3,
  suspicious_threshold: 0.5,
  use_yolo: true,
};

const emptyWebcam = {
  running: false,
  phase: "stopped",
  status: "stopped",
  reason: "not started",
  probability: 0,
  elapsed_seconds: 0,
  warmup_seconds: 0,
  captured_frames: 0,
  processed_sampled_frames: 0,
  sequences_checked: 0,
  suspicious_sequences: 0,
  normal_sequences: 0,
  object_detections: 0,
  phone_detections: 0,
  book_copy_detections: 0,
  chit_detections: 0,
  laptop_detections: 0,
  object_score: 0,
  object_rule_triggered: false,
  object_reason: "normal",
  sequence_log: [],
  run: null,
  error: null,
};

function percent(value) {
  const number = Number(value) || 0;
  return `${(number * 100).toFixed(1)}%`;
}

function fixed(value, digits = 2) {
  const number = Number(value);
  return Number.isFinite(number) ? number.toFixed(digits) : "0.00";
}

function percentageValue(value) {
  const number = Number(value);
  return Number.isFinite(number) ? `${number.toFixed(1)}%` : "0.0%";
}

function statusTone(status) {
  const value = String(status ?? "").toLowerCase();
  if (value.includes("suspicious") || value.includes("missing") || value.includes("error")) {
    return "danger";
  }
  if (value.includes("ready") || value.includes("normal") || value.includes("complete")) {
    return "ok";
  }
  if (value.includes("running") || value.includes("processing") || value.includes("warm")) {
    return "info";
  }
  return "neutral";
}

function modelState(modelInfo) {
  if (!modelInfo) {
    return { label: "Checking", tone: "info", ready: false };
  }
  if (modelInfo.error) {
    return { label: "Backend offline", tone: "danger", ready: false };
  }
  if (modelInfo.model_exists) {
    return { label: "Ready", tone: "ok", ready: true };
  }
  return { label: "Missing", tone: "danger", ready: false };
}

function objectSummary(row = {}) {
  if (row.object_reason && row.object_reason !== "normal") {
    return row.object_reason;
  }

  const parts = [
    ["phone", row.phone_detections],
    ["book/copy", row.book_copy_detections],
    ["chit", row.chit_detections],
    ["laptop", row.laptop_detections],
  ]
    .map(([label, value]) => [label, Number(value) || 0])
    .filter(([, value]) => value > 0)
    .map(([label, value]) => `${label}: ${value}`);

  return parts.length ? parts.join(", ") : "-";
}

function fileUrl(path) {
  if (!path) return "";
  return `${API_BASE}${path}`;
}

function StatusPill({ children, tone = "neutral" }) {
  return <span className={`status-pill ${tone}`}>{children}</span>;
}

function Metric({ label, value, tone = "neutral" }) {
  return (
    <div className={`metric ${tone}`}>
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function SectionTitle({ eyebrow, title, meta }) {
  return (
    <div className="panel-title">
      <div>
        {eyebrow && <p className="section-eyebrow">{eyebrow}</p>}
        <h2>{title}</h2>
      </div>
      {meta && <span>{meta}</span>}
    </div>
  );
}

function ScoreMeter({ value, label = "Suspicious score" }) {
  const number = Math.max(0, Math.min(1, Number(value) || 0));
  return (
    <div className="score-meter">
      <div className="score-meter-head">
        <span>{label}</span>
        <strong>{percent(number)}</strong>
      </div>
      <div className="score-track">
        <span style={{ width: `${number * 100}%` }} />
      </div>
    </div>
  );
}

function DashboardOverview({ modelInfo, runs, webcam, selectedFile, activeTab }) {
  const currentModel = modelState(modelInfo);
  const liveStatus = webcam.running ? webcam.status : webcam.phase;

  return (
    <section className="overview-grid" aria-label="Dashboard overview">
      <Metric label="Model" value={currentModel.label} tone={currentModel.tone} />
      <Metric label="Workspace" value={activeTab.replace("-", " ")} tone="info" />
      <Metric label="Selected video" value={selectedFile?.name ?? "None"} />
      <Metric label="Saved runs" value={runs.length} />
      <Metric label="Live status" value={String(liveStatus ?? "Stopped")} tone={statusTone(liveStatus)} />
    </section>
  );
}

function SettingsPanel({ settings, setSettings, actualLabel, setActualLabel }) {
  function update(name, value) {
    setSettings((current) => ({ ...current, [name]: value }));
  }

  return (
    <aside className="settings-panel">
      <SectionTitle eyebrow="Controls" title="Analysis Settings" meta="model input" />

      <div className="settings-section">
        <h3>Sequence Window</h3>
        <label>
          Sequence length
          <input
            type="number"
            min="5"
            max="180"
            step="5"
            value={settings.sequence_length}
            onChange={(event) => update("sequence_length", Number(event.target.value))}
          />
        </label>

        <label>
          Sequence stride
          <input
            type="number"
            min="1"
            max="120"
            step="5"
            value={settings.sequence_stride}
            onChange={(event) => update("sequence_stride", Number(event.target.value))}
          />
        </label>

        <label>
          Frame stride
          <input
            type="number"
            min="1"
            max="30"
            step="1"
            value={settings.frame_stride}
            onChange={(event) => update("frame_stride", Number(event.target.value))}
          />
        </label>
      </div>

      <div className="settings-section">
        <h3>Decision Rules</h3>
        <label>
          <span className="field-line">
            Suspicious threshold
            <b>{fixed(settings.suspicious_threshold, 2)}</b>
          </span>
          <input
            type="range"
            min="0.1"
            max="0.95"
            step="0.05"
            value={settings.suspicious_threshold}
            onChange={(event) => update("suspicious_threshold", Number(event.target.value))}
          />
        </label>

        <label>
          Actual label
          <select value={actualLabel} onChange={(event) => setActualLabel(event.target.value)}>
            <option value="unknown">Unknown</option>
            <option value="normal">Normal</option>
            <option value="suspicious">Suspicious</option>
          </select>
        </label>

        <label className="toggle-row">
          <input
            type="checkbox"
            checked={settings.use_yolo}
            onChange={(event) => update("use_yolo", event.target.checked)}
          />
          <span>YOLO object detection</span>
        </label>
      </div>
    </aside>
  );
}

function Timeline({ rows = [] }) {
  if (!rows.length) {
    return <p className="muted">No sequence rows yet.</p>;
  }

  return (
    <div className="timeline" aria-label="Suspicious probability timeline">
      {rows.map((row, index) => {
        const probability = Number(row.suspicious_probability ?? row.probability ?? 0);
        const status = String(row.prediction ?? row.status ?? "normal").toLowerCase();
        return (
          <span
            key={`${row.sequence ?? index}-${row.start_time ?? row.time_sec ?? index}`}
            className={`timeline-bar ${status}`}
            title={`Sequence ${row.sequence ?? index + 1}: ${status}, ${fixed(probability, 2)}`}
            style={{ height: `${18 + probability * 82}px` }}
          />
        );
      })}
    </div>
  );
}

function ConfusionMatrix({ evaluation }) {
  if (!evaluation?.confusion_matrix) {
    return <p className="muted">Select an actual label to save evaluation metrics for a run.</p>;
  }

  const matrix = evaluation.confusion_matrix;
  return (
    <table className="matrix-table">
      <thead>
        <tr>
          <th />
          <th>Predicted normal</th>
          <th>Predicted suspicious</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <th>Actual normal</th>
          <td>{matrix?.[0]?.[0] ?? 0}</td>
          <td>{matrix?.[0]?.[1] ?? 0}</td>
        </tr>
        <tr>
          <th>Actual suspicious</th>
          <td>{matrix?.[1]?.[0] ?? 0}</td>
          <td>{matrix?.[1]?.[1] ?? 0}</td>
        </tr>
      </tbody>
    </table>
  );
}

const chartLabels = {
  chart_prediction_distribution_svg: "Prediction Distribution",
  chart_behavior_mix_svg: "Behavior Mix",
  chart_object_evidence_svg: "Object Evidence",
  chart_probability_timeline_svg: "Probability Timeline",
  chart_evaluation_metrics_svg: "Evaluation Metrics",
  chart_confusion_matrix_svg: "Confusion Matrix",
};

function chartFileEntries(files = {}) {
  return Object.entries(files).filter(([key]) => key.startsWith("chart_") && key.endsWith("_svg"));
}

function RunCharts({ files }) {
  const entries = chartFileEntries(files);
  if (!entries.length) {
    return <p className="muted">Graphs will appear here after the run is saved.</p>;
  }

  return (
    <div className="chart-grid">
      {entries.map(([key, link]) => (
        <figure className="chart-card" key={key}>
          <img src={fileUrl(link)} alt={chartLabels[key] ?? key.replaceAll("_", " ")} />
          <figcaption>{chartLabels[key] ?? key.replaceAll("_", " ")}</figcaption>
        </figure>
      ))}
    </div>
  );
}

function RunFileLinks({ files }) {
  const entries = Object.entries(files ?? {});
  if (!entries.length) return null;

  return (
    <div className="file-row">
      {entries.map(([key, link]) => (
        <a key={key} href={fileUrl(link)} target="_blank" rel="noreferrer">
          {key.replaceAll("_", " ")}
        </a>
      ))}
    </div>
  );
}

function FinalRunSummary({ run }) {
  if (!run) return null;

  const summary = run.summary ?? {};
  const score = summary.max_suspicious_probability ?? summary.last_probability ?? 0;
  const totalSequences = summary.total_sequences ?? summary.sequences_checked ?? 0;

  return (
    <div className="final-run-summary">
      <div className="metric-grid compact">
        <Metric label="Status" value={String(summary.overall_status ?? "-").toUpperCase()} />
        <Metric label="Final score" value={percent(score)} />
        <Metric label="Suspicious sequences" value={summary.suspicious_sequences ?? 0} />
        <Metric label="Total sequences" value={totalSequences} />
        <Metric label="Object hits" value={summary.object_detections ?? 0} />
        <Metric label="Saved locally" value={run.id ?? "-"} />
      </div>

      <div>
        <SectionTitle
          eyebrow="Graphs"
          title="Final Result Charts"
          meta={run.evaluation ? "matrix saved" : "ground truth needed"}
        />
        <RunCharts files={run.files} />
      </div>

      <div>
        <SectionTitle
          eyebrow="Ground Truth"
          title="Confusion Matrix"
          meta={run.evaluation ? run.evaluation.actual_label : "actual label not selected"}
        />
        <ConfusionMatrix evaluation={run.evaluation} />
      </div>

      <RunFileLinks files={run.files} />
    </div>
  );
}

function SequenceTable({ rows = [] }) {
  if (!rows.length) {
    return <p className="muted">No sequence log available.</p>;
  }

  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Seq</th>
            <th>Start</th>
            <th>End</th>
            <th>Status</th>
            <th>Score</th>
            <th>Model</th>
            <th>Evidence</th>
            <th>Rule</th>
            <th>Objects</th>
            <th>Reason</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row, index) => (
            <tr key={`${row.sequence ?? index}-${row.start_time ?? row.time_sec ?? index}`}>
              <td>{row.sequence ?? index + 1}</td>
              <td>{row.start_time ?? row.time_sec ?? "-"}</td>
              <td>{row.end_time ?? "-"}</td>
              <td>
                <span className={`status-dot ${String(row.prediction ?? row.status).toLowerCase()}`}>
                  {row.prediction ?? row.status}
                </span>
              </td>
              <td>{fixed(row.suspicious_probability ?? row.probability, 4)}</td>
              <td>{row.model_prediction ?? "-"}</td>
              <td>{String(row.model_supported ?? "-")}</td>
              <td>{String(row.rule_triggered ?? false)}</td>
              <td>{objectSummary(row)}</td>
              <td>{row.reason ?? "-"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function ResultView({ payload }) {
  if (!payload) return null;

  const result = payload.result;
  const run = payload.run;
  const evaluation = payload.evaluation;
  const rows = result?.sequence_predictions ?? [];
  const summary = run?.summary ?? {};
  const status = result?.overall_status ?? summary.overall_status ?? "unknown";
  const score = result?.max_suspicious_probability ?? summary.max_suspicious_probability ?? 0;
  const suspicious = result?.suspicious_sequences ?? summary.suspicious_sequences ?? 0;
  const total = result?.total_sequences ?? summary.total_sequences ?? 0;
  const topReasons = result?.top_reasons ?? summary.top_reasons ?? [];

  return (
    <section className="result-section">
      <div className={`verdict-strip ${statusTone(status)}`}>
        <div>
          <p className="section-eyebrow">Final Verdict</p>
          <h2>{String(status).toUpperCase()}</h2>
        </div>
        <ScoreMeter value={score} />
      </div>

      <div className="metric-grid">
        <Metric label="Status" value={String(status).toUpperCase()} tone={status === "suspicious" ? "danger" : "ok"} />
        <Metric label="Max suspicious score" value={percent(score)} />
        <Metric label="Suspicious sequences" value={`${suspicious} / ${total}`} />
        <Metric label="Saved run" value={run?.id ?? "-"} />
      </div>

      <div className="split">
        <div className="surface">
          <SectionTitle eyebrow="Evidence" title="Top Reasons" meta={`${topReasons.length} signals`} />
          {topReasons.length ? (
            <div className="reason-list">
              {topReasons.map((item) => (
                <p key={item[0]}>
                  <span>{item[0]}</span>
                  <strong>{item[1]}</strong>
                </p>
              ))}
            </div>
          ) : (
            <p className="muted">No suspicious reasons found.</p>
          )}
        </div>

        <div className="surface">
          <SectionTitle
            eyebrow="Ground Truth"
            title="Evaluation"
            meta={evaluation ? evaluation.actual_label : "not selected"}
          />
          {evaluation && (
            <div className="mini-metrics">
              <Metric label="Accuracy" value={percent(evaluation.accuracy)} />
              <Metric label="Precision" value={percent(evaluation.precision)} />
              <Metric label="Recall" value={percent(evaluation.recall)} />
              <Metric label="F1" value={percent(evaluation.f1)} />
            </div>
          )}
          <ConfusionMatrix evaluation={evaluation} />
        </div>
      </div>

      <div className="surface">
        <SectionTitle
          eyebrow="Graphs"
          title="Saved Result Charts"
          meta={run?.files?.chart_confusion_matrix_svg ? "with matrix" : "matrix needs label"}
        />
        <RunCharts files={run?.files} />
      </div>

      <div className="surface">
        <SectionTitle eyebrow="Sequence Flow" title="Probability Timeline" meta={`${rows.length} sequences`} />
        <Timeline rows={rows} />
      </div>

      <RunFileLinks files={run?.files} />

      <div className="surface">
        <SectionTitle eyebrow="Audit Trail" title="Sequence Log" meta={`${rows.length} rows`} />
        <SequenceTable rows={rows} />
      </div>
    </section>
  );
}

function ModelPanel({ modelInfo }) {
  const metadata = modelInfo?.metadata ?? {};
  const report = metadata.classification_report ?? {};
  const suspicious = report["1"] ?? {};
  const featureCount = modelInfo?.feature_columns?.length ?? metadata.feature_columns?.length ?? 0;
  const sequenceLength = metadata.sequence_length ?? 30;
  const currentModel = modelState(modelInfo);

  return (
    <section className="model-grid">
      <div className="surface">
        <SectionTitle
          eyebrow="Training Snapshot"
          title="Saved Model"
          meta={currentModel.label.toLowerCase()}
        />
        <div className="metric-grid compact">
          <Metric label="Accuracy" value={report.accuracy ? percent(report.accuracy) : "N/A"} />
          <Metric label="Precision" value={suspicious.precision ? percent(suspicious.precision) : "N/A"} />
          <Metric label="Recall" value={suspicious.recall ? percent(suspicious.recall) : "N/A"} />
          <Metric label="F1" value={suspicious["f1-score"] ? percent(suspicious["f1-score"]) : "N/A"} />
          <Metric label="Total sequences" value={metadata.total_sequences ?? "N/A"} />
          <Metric label="Test sequences" value={metadata.test_sequences ?? "N/A"} />
        </div>
        {metadata.confusion_matrix && (
          <ConfusionMatrix evaluation={{ confusion_matrix: metadata.confusion_matrix }} />
        )}
      </div>

      <div className="surface">
        <SectionTitle eyebrow="Network" title="Architecture" meta="Bi-LSTM" />
        <div className="architecture">
          <span>Input {sequenceLength} x {featureCount}</span>
          <span>Bidirectional LSTM 64</span>
          <span>Dropout 0.3</span>
          <span>Dense 32 ReLU</span>
          <span>Dropout 0.2</span>
          <span>Dense 1 Sigmoid</span>
        </div>
      </div>

      <div className="surface">
        <SectionTitle eyebrow="Input Signals" title="Features" meta={`${featureCount} columns`} />
        <div className="feature-list">
          {(modelInfo?.feature_columns ?? []).map((feature) => (
            <span key={feature}>{feature}</span>
          ))}
        </div>
      </div>
    </section>
  );
}

function SavedRuns({ runs, selectedRun, setSelectedRun, runRows, refreshRuns }) {
  return (
    <section className="runs-layout">
      <aside className="run-list">
        <div className="panel-title">
          <div>
            <p className="section-eyebrow">History</p>
            <h2>Saved Runs</h2>
          </div>
          <button onClick={refreshRuns}>Refresh</button>
        </div>
        {runs.length === 0 && <p className="muted">No saved runs yet.</p>}
        {runs.map((run) => (
          <button
            key={run.id}
            className={selectedRun?.id === run.id ? "run-button active" : "run-button"}
            onClick={() => setSelectedRun(run)}
          >
            <strong>{run.input_name ?? run.id}</strong>
            <span>{run.created_at ?? run.id}</span>
            <small>{run.mode}</small>
          </button>
        ))}
      </aside>

      <div className="surface">
        {selectedRun ? (
          <>
            <SectionTitle eyebrow="Selected Run" title={selectedRun.input_name} meta={selectedRun.mode} />
            <div className="metric-grid compact">
              <Metric label="Status" value={selectedRun.summary?.overall_status ?? "-"} />
              <Metric
                label="Score"
                value={percent(
                  selectedRun.summary?.max_suspicious_probability ??
                    selectedRun.summary?.last_probability ??
                    0
                )}
              />
              <Metric label="Suspicious" value={selectedRun.summary?.suspicious_sequences ?? 0} />
              <Metric label="Sequences" value={selectedRun.summary?.total_sequences ?? selectedRun.summary?.sequences_checked ?? 0} />
              <Metric label="Normal behavior" value={percentageValue(selectedRun.summary?.normal_behavior_percentage)} />
              <Metric label="Object hits" value={selectedRun.summary?.object_detections ?? 0} />
            </div>
            <ConfusionMatrix evaluation={selectedRun.evaluation} />
            <RunCharts files={selectedRun.files} />
            <RunFileLinks files={selectedRun.files} />
            <SequenceTable rows={runRows} />
          </>
        ) : (
          <p className="muted">Select a saved run.</p>
        )}
      </div>
    </section>
  );
}

function App() {
  const [modelInfo, setModelInfo] = useState(null);
  const [settings, setSettings] = useState(emptySettings);
  const [actualLabel, setActualLabel] = useState("unknown");
  const [activeTab, setActiveTab] = useState("upload");
  const [message, setMessage] = useState("");
  const [selectedFile, setSelectedFile] = useState(null);
  const [resultPayload, setResultPayload] = useState(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [webcam, setWebcam] = useState(emptyWebcam);
  const [cameraIndex, setCameraIndex] = useState(0);
  const [durationSeconds, setDurationSeconds] = useState(30);
  const [feedVersion, setFeedVersion] = useState(0);
  const [runs, setRuns] = useState([]);
  const [selectedRun, setSelectedRun] = useState(null);
  const [runRows, setRunRows] = useState([]);

  const previewUrl = useMemo(
    () => (selectedFile ? URL.createObjectURL(selectedFile) : null),
    [selectedFile]
  );

  async function fetchJson(path, options = {}) {
    const { timeout = 12000, ...fetchOptions } = options;
    const controller = new AbortController();
    const timeoutId = window.setTimeout(() => controller.abort(), timeout);
    try {
      const response = await fetch(`${API_BASE}${path}`, {
        ...fetchOptions,
        signal: controller.signal,
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.detail || `Request failed: ${response.status}`);
      }
      return data;
    } finally {
      window.clearTimeout(timeoutId);
    }
  }

  async function loadModel() {
    setModelInfo(null);
    try {
      const data = await fetchJson("/api/model", { timeout: 15000 });
      setModelInfo(data);
      setSettings({ ...emptySettings, ...data.default_settings });
      setMessage("");
    } catch (error) {
      setModelInfo({ error: true, error_message: error.message });
      setMessage("Backend is slow or offline on port 5001. Restart the backend if this stays red.");
    }
  }

  async function refreshRuns() {
    const data = await fetchJson("/api/runs", { timeout: 10000 });
    setRuns(data);
    if (!selectedRun && data.length) {
      setSelectedRun(data[0]);
    }
  }

  async function refreshWebcam(options = {}) {
    try {
      const data = await fetchJson("/api/webcam/status", { timeout: 8000 });
      setWebcam({ ...emptyWebcam, ...data });
      if (data.run) {
        setSelectedRun(data.run);
        refreshRuns();
      }
    } catch (error) {
      if (!options.silent) {
        setMessage("Backend is not reachable on port 5001.");
      }
    }
  }

  async function analyzeVideo() {
    if (!selectedFile) return;
    setAnalyzing(true);
    setMessage("Processing video...");
    setResultPayload(null);

    const form = new FormData();
    form.append("video", selectedFile);
    form.append("sequence_length", String(settings.sequence_length));
    form.append("sequence_stride", String(settings.sequence_stride));
    form.append("frame_stride", String(settings.frame_stride));
    form.append("suspicious_threshold", String(settings.suspicious_threshold));
    form.append("use_yolo", settings.use_yolo ? "true" : "false");
    form.append("actual_label", actualLabel);

    try {
      const response = await fetch(`${API_BASE}/api/analyze-video`, {
        method: "POST",
        body: form,
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.detail || "Video analysis failed.");
      }
      setResultPayload(data);
      setMessage(`Saved run ${data.run?.id ?? ""}`);
      await refreshRuns();
    } catch (error) {
      setMessage(error.message);
    } finally {
      setAnalyzing(false);
    }
  }

  async function startWebcam() {
    setMessage("Starting webcam test...");
    setFeedVersion(Date.now());
    try {
      const response = await fetch(`${API_BASE}/api/webcam/start`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          ...settings,
          camera_index: cameraIndex,
          duration_seconds: durationSeconds,
          actual_label: actualLabel,
        }),
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.detail || "Could not start webcam.");
      }
      setWebcam({ ...emptyWebcam, ...data });
      setMessage("Webcam test running.");
    } catch (error) {
      setMessage(error.message);
    }
  }

  async function stopWebcam() {
    setMessage("Stopping webcam test...");
    try {
      await fetch(`${API_BASE}/api/webcam/stop`, { method: "POST" });
      await refreshWebcam();
      setMessage("Stop requested. Saving run when the worker finishes.");
    } catch {
      setMessage("Could not stop webcam.");
    }
  }

  useEffect(() => {
    loadModel();
    refreshRuns().catch(() => {});
    refreshWebcam().catch(() => {});
  }, []);

  useEffect(() => {
    if (activeTab !== "live" && !webcam.running) {
      return undefined;
    }
    const intervalMs = webcam.running ? 1500 : 5000;
    const timer = window.setInterval(() => refreshWebcam({ silent: true }), intervalMs);
    return () => window.clearInterval(timer);
  }, [activeTab, webcam.running]);

  useEffect(() => {
    if (!selectedRun?.id) {
      setRunRows([]);
      return;
    }
    fetch(`${API_BASE}/api/runs/${selectedRun.id}/sequence-log`)
      .then((response) => response.json())
      .then(setRunRows)
      .catch(() => setRunRows([]));
  }, [selectedRun?.id]);

  useEffect(() => {
    return () => {
      if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
      }
    };
  }, [previewUrl]);

  const currentModel = modelState(modelInfo);
  const canAnalyze = Boolean(currentModel.ready && selectedFile && !analyzing);
  const webcamScore = Number(webcam.probability) || 0;

  return (
    <main className="app-shell">
      <header className="app-header">
        <div>
          <p className="eyebrow">Human Pose Estimation Dashboard</p>
          <h1>Exam Cheating Detection</h1>
          <p className="header-copy">
            Upload review, live monitoring, saved evidence, and model diagnostics in one ordered workspace.
          </p>
        </div>
        <div className="header-status">
          <StatusPill tone={currentModel.tone}>
            Model {currentModel.label.toLowerCase()}
          </StatusPill>
          <StatusPill tone="neutral">API {API_BASE || "same origin"}</StatusPill>
        </div>
      </header>

      {message && <div className="notice">{message}</div>}

      <DashboardOverview
        modelInfo={modelInfo}
        runs={runs}
        webcam={webcam}
        selectedFile={selectedFile}
        activeTab={activeTab}
      />

      <nav className="tabs" aria-label="Dashboard sections">
        {[
          ["upload", "Upload Video"],
          ["live", "Live Webcam"],
          ["runs", "Saved Runs"],
          ["model", "Model"],
        ].map(([key, label]) => (
          <button
            key={key}
            className={activeTab === key ? "active" : ""}
            onClick={() => setActiveTab(key)}
          >
            {label}
          </button>
        ))}
      </nav>

      {activeTab === "upload" && (
        <section className="workspace">
          <SettingsPanel
            settings={settings}
            setSettings={setSettings}
            actualLabel={actualLabel}
            setActualLabel={setActualLabel}
          />

          <div className="main-column">
            <section className="surface upload-surface">
              <SectionTitle
                eyebrow="Upload Review"
                title="Video Analysis"
                meta={selectedFile?.name ?? "no file selected"}
              />

              <div className="analysis-layout">
                <div>
                  <div className="upload-row">
                    <input
                      type="file"
                      accept="video/mp4,video/avi,video/mov,video/mkv,video/webm"
                      onChange={(event) => setSelectedFile(event.target.files?.[0] ?? null)}
                    />
                    <button className="primary" onClick={analyzeVideo} disabled={!canAnalyze}>
                      {analyzing ? "Analyzing..." : "Analyze Video"}
                    </button>
                  </div>

                  <div className="video-box">
                    {previewUrl ? (
                      <video src={previewUrl} controls />
                    ) : (
                      <div className="empty-box">Select a video file</div>
                    )}
                  </div>
                </div>

                <div className="action-rail">
                  <Metric label="File" value={selectedFile?.name ?? "Waiting"} />
                  <Metric label="Threshold" value={fixed(settings.suspicious_threshold, 2)} tone="info" />
                  <Metric label="Object scan" value={settings.use_yolo ? "On" : "Off"} />
                </div>
              </div>
            </section>

            <ResultView payload={resultPayload} />
          </div>
        </section>
      )}

      {activeTab === "live" && (
        <section className="workspace">
          <SettingsPanel
            settings={settings}
            setSettings={setSettings}
            actualLabel={actualLabel}
            setActualLabel={setActualLabel}
          />

          <div className="main-column">
            <section className="surface">
              <SectionTitle eyebrow="Real Time" title="Live Webcam" meta={webcam.phase} />

              <div className="webcam-controls">
                <label>
                  Camera
                  <input
                    type="number"
                    min="0"
                    max="5"
                    value={cameraIndex}
                    disabled={webcam.running}
                    onChange={(event) => setCameraIndex(Number(event.target.value))}
                  />
                </label>
                <label>
                  Duration seconds
                  <input
                    type="number"
                    min="5"
                    max="300"
                    step="5"
                    value={durationSeconds}
                    disabled={webcam.running}
                    onChange={(event) => setDurationSeconds(Number(event.target.value))}
                  />
                </label>
                <button className="primary" onClick={startWebcam} disabled={webcam.running || !modelInfo?.model_exists}>
                  Start
                </button>
                <button onClick={stopWebcam} disabled={!webcam.running}>
                  Stop
                </button>
              </div>

              <div className="live-layout">
                <div className="video-box live">
                  {webcam.running ? (
                    <img
                      src={`${API_BASE}/api/webcam/feed?v=${feedVersion}`}
                      alt="Live webcam feed"
                    />
                  ) : (
                    <div className="empty-box">{webcam.error || "Webcam stopped"}</div>
                  )}
                </div>
                <div className="live-metrics">
                  <Metric
                    label="Status"
                    value={String(webcam.status).toUpperCase()}
                    tone={webcam.status === "suspicious" ? "danger" : webcam.status === "normal" ? "ok" : "neutral"}
                  />
                  <Metric label="Score" value={percent(webcamScore)} />
                  <Metric label="Elapsed" value={`${fixed(webcam.elapsed_seconds, 1)}s`} />
                  <Metric label="Warm-up" value={`${fixed(webcam.warmup_seconds, 1)}s`} />
                  <Metric label="Captured" value={webcam.captured_frames ?? 0} />
                  <Metric label="Analyzed" value={webcam.processed_sampled_frames ?? 0} />
                  <Metric label="Sequences" value={webcam.sequences_checked} />
                  <Metric label="Suspicious" value={webcam.suspicious_sequences} />
                  <Metric label="Object hits" value={webcam.object_detections ?? 0} />
                  <Metric label="Phone hits" value={webcam.phone_detections ?? 0} />
                  <Metric label="Chit hits" value={webcam.chit_detections ?? 0} />
                </div>
              </div>
            </section>

            <div className="surface">
              <SectionTitle
                eyebrow="Current Session"
                title="Live Sequence Log"
                meta={`${webcam.sequence_log?.length ?? 0} rows`}
              />
              <Timeline rows={webcam.sequence_log ?? []} />
              <SequenceTable rows={webcam.sequence_log ?? []} />
            </div>

            {webcam.run && !webcam.running && (
              <div className="surface final-live-result">
                <SectionTitle
                  eyebrow="Final Result"
                  title="Saved Live Webcam Result"
                  meta={webcam.run.id}
                />
                <FinalRunSummary run={webcam.run} />
              </div>
            )}
          </div>
        </section>
      )}

      {activeTab === "runs" && (
        <SavedRuns
          runs={runs}
          selectedRun={selectedRun}
          setSelectedRun={setSelectedRun}
          runRows={runRows}
          refreshRuns={refreshRuns}
        />
      )}

      {activeTab === "model" && <ModelPanel modelInfo={modelInfo} />}
    </main>
  );
}

export default App;
