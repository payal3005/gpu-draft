import React, { useState, useEffect, useRef, useCallback } from 'react';
import wsService from './services/websocket';

// ─── helpers ────────────────────────────────────────────────────────────────
const API = 'http://localhost:8000';

const severityColor = {
  LOW:       'text-emerald-400 bg-emerald-500/10 border-emerald-500/30',
  MEDIUM:    'text-amber-400  bg-amber-500/10  border-amber-500/30',
  HIGH:      'text-orange-400 bg-orange-500/10 border-orange-500/30',
  'VERY HIGH':'text-red-400   bg-red-500/10   border-red-500/30',
};

const statusColor = (gpu) => {
  if (gpu.crashed) return 'text-red-400 bg-red-500/10 border-red-500/30';
  if (gpu.memory > 80 || gpu.queue_length > 3) return 'text-orange-400 bg-orange-500/10 border-orange-500/30';
  if (gpu.memory > 50 || gpu.queue_length > 1) return 'text-amber-400 bg-amber-500/10 border-amber-500/30';
  return 'text-emerald-400 bg-emerald-500/10 border-emerald-500/30';
};

const statusLabel = (gpu) => {
  if (gpu.crashed) return 'CRASHED';
  if (gpu.cooldown > 0) return 'COOLDOWN';
  if (gpu.memory > 80 || gpu.queue_length > 3) return 'HIGH LOAD';
  if (gpu.running_tasks > 0 || gpu.queue_length > 0) return 'BUSY';
  return 'IDLE';
};

const bar = (pct, color = 'bg-cyan-500') => (
  <div className="h-1.5 bg-slate-900 rounded-full overflow-hidden">
    <div
      className={`h-full rounded-full transition-all duration-500 ${color}`}
      style={{ width: `${Math.min(100, Math.max(0, pct))}%` }}
    />
  </div>
);

const tempColor = (t) =>
  t >= 80 ? 'text-red-400' : t >= 70 ? 'text-orange-400' : t >= 60 ? 'text-amber-400' : 'text-emerald-400';

// ─── ScoreBar ────────────────────────────────────────────────────────────────
function ScoreBar({ label, score, isSelected }) {
  const pct = Math.max(0, Math.min(100, (score / 12) * 100));
  return (
    <div className={`flex items-center gap-2 text-xs ${isSelected ? 'font-bold' : ''}`}>
      <span className={`w-14 shrink-0 ${isSelected ? 'text-emerald-400' : 'text-slate-400'}`}>{label}</span>
      <div className="flex-1 h-2 bg-slate-900 rounded-full overflow-hidden">
        <div
          className={`h-full rounded-full transition-all duration-700 ${isSelected ? 'bg-emerald-400' : 'bg-slate-600'}`}
          style={{ width: `${pct}%` }}
        />
      </div>
      <span className={`w-12 text-right tabular-nums ${isSelected ? 'text-emerald-400' : 'text-slate-400'}`}>
        {score > -50 ? score.toFixed(4) : 'N/A'}
      </span>
      {isSelected && <span className="text-emerald-400 text-[10px]">✓ SELECTED</span>}
    </div>
  );
}

// ─── Main App ────────────────────────────────────────────────────────────────
export default function App() {
  const [scheduler, setScheduler]         = useState('marl');
  const [speed, setSpeed]                 = useState('Medium');
  const [systemStatus, setSystemStatus]   = useState('Disconnected');
  const [isRunning, setIsRunning]         = useState(false);

  // GPU cluster state
  const [gpus, setGpus] = useState([
    { id: 1, memory: 0, temperature: 30, utilization: 0, queue_length: 0, running_tasks: 0, completed_tasks: 0, fragmentation: 0, crashed: false, cooldown: 0 },
    { id: 2, memory: 0, temperature: 30, utilization: 0, queue_length: 0, running_tasks: 0, completed_tasks: 0, fragmentation: 0, crashed: false, cooldown: 0 },
    { id: 3, memory: 0, temperature: 30, utilization: 0, queue_length: 0, running_tasks: 0, completed_tasks: 0, fragmentation: 0, crashed: false, cooldown: 0 },
    { id: 4, memory: 0, temperature: 30, utilization: 0, queue_length: 0, running_tasks: 0, completed_tasks: 0, fragmentation: 0, crashed: false, cooldown: 0 },
  ]);

  const [metrics, setMetrics]             = useState({});
  const [logs, setLogs]                   = useState([{ id: '000', time: '000', type: 'info', message: 'Simulation initialized' }]);
  const [videoQueue, setVideoQueue]       = useState([]);
  const [marlDecision, setMarlDecision]   = useState(null);
  const [currentVideoMeta, setCurrentVideoMeta] = useState(null);
  const [previewUrl, setPreviewUrl]       = useState(null);

  // Upload state
  const [uploadedVideo, setUploadedVideo] = useState(null);
  const [videoAnalysis, setVideoAnalysis] = useState(null);
  const [uploading, setUploading] = useState(false);
  const fileInputRef = useRef(null); 
  const [uploadError, setUploadError]     = useState('');
  const dropZoneRef                       = useRef(null);

  // ── WebSocket connection ───────────────────────────────────────────────────
  useEffect(() => {
    wsService.connect((data) => {
      if (data.gpus)            setGpus(data.gpus.map(g => ({ ...g, memory: g.memory ?? 0 })));
      if (data.metrics)         setMetrics(data.metrics);
      if (data.running !== undefined) setIsRunning(data.running);
      if (data.events) {
        setLogs(prev => [...data.events.map(e => ({ id: e.id, time: e.time, type: e.type, message: e.message })), ...prev].slice(0, 30));
      }
      if (data.video_queue)     setVideoQueue(data.video_queue);
      if (data.last_marl_decision && Object.keys(data.last_marl_decision).length)
        setMarlDecision(data.last_marl_decision);
      if (data.last_video_meta && Object.keys(data.last_video_meta).length)
        setCurrentVideoMeta(data.last_video_meta);
    }, setSystemStatus);
    return () => wsService.disconnect();
  }, []);

  // ── Control helpers ────────────────────────────────────────────────────────
  const post = async (endpoint, body = {}) => {
    try {
      await fetch(`${API}${endpoint}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
    } catch (err) { console.error(err); }
  };

  const applyScheduler = () => {
    const map = { MARL: 'marl', 'Single RL': 'rl', FCFS: 'fcfs', 'Round Robin': 'round_robin', 'Least Loaded': 'least_loaded', Random: 'random' };
    post('/set-scheduler', { scheduler: map[scheduler] || 'marl' });
  };

  // ── Drag & Drop ───────────────────────────────────────────────────────────
  const onDragOver  = useCallback((e) => { e.preventDefault(); dropZoneRef.current?.classList.add('border-cyan-500'); }, []);
  const onDragLeave = useCallback(() => dropZoneRef.current?.classList.remove('border-cyan-500'), []);
  const onDrop      = useCallback((e) => {
    e.preventDefault();
    dropZoneRef.current?.classList.remove('border-cyan-500');
    const file = e.dataTransfer.files[0];
    if (file) setUploadedVideo(file);
  }, []);

  const onFileChange = (e) => {
    const file = e.target.files[0];
    if (file) setUploadedVideo(file);
  };

  // ── Video Upload & Analysis ───────────────────────────────────────────────
  const handleUpload = async () => {
    if (!uploadedVideo) return;
    setUploading(true);
    setUploadError('');

    const formData = new FormData();
    formData.append('file', uploadedVideo);

    try {
      const res = await fetch(`${API}/analyze-video`, { method: 'POST', body: formData });
      const data = await res.json();

      if (data.error) {
        setUploading(false);
        setUploadError(data.error);
        return;
      }

      // Set local preview URL from uploaded file
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      const url = URL.createObjectURL(uploadedVideo);
      setPreviewUrl(url);

      // Persist meta locally (WS will also push it)
      if (data.meta) setCurrentVideoMeta(data.meta);
      if (data.decision) setMarlDecision({ ...data.decision, task_meta: data.meta });

      setUploading(false);
    } catch (err) {
      setUploading(false);
      setUploadError('Upload failed: ' + err.message);
    }
  };

  const SUPPORTED = '.mp4,.avi,.mov,.mkv,.webm';

  // ── Render ─────────────────────────────────────────────────────────────────
  return (
    <div className="min-h-screen bg-[#030712] text-slate-100 p-4 space-y-4 font-sans text-sm">

      {/* ── HEADER ─────────────────────────────────────────────────────────── */}
      <header className="flex justify-between items-center bg-slate-900/40 border border-white/10 rounded-2xl p-4 px-6 backdrop-blur-xl">
        <div className="flex items-center gap-3">
          <span className="text-cyan-400 text-lg">⬡</span>
          <div>
            <h2 className="text-[10px] font-semibold tracking-widest text-cyan-400 uppercase">Dynamic Video GPU Scheduling</h2>
            <h1 className="text-xl font-bold tracking-tight text-white">AETHERGRID</h1>
          </div>
        </div>
        <div className="flex gap-2 items-center flex-wrap">
          <span className={`px-3 py-1 rounded-full text-xs font-medium flex items-center gap-1.5 border ${
            systemStatus === 'Connected'
              ? 'bg-emerald-500/10 text-emerald-400 border-emerald-500/30'
              : 'bg-amber-500/10 text-amber-400 border-amber-500/30'
          }`}>
            <span className={`w-2 h-2 rounded-full ${systemStatus === 'Connected' ? 'bg-emerald-400 animate-pulse' : 'bg-amber-400'}`} />
            {systemStatus}
          </span>
          <span className="px-3 py-1 rounded-lg text-xs bg-slate-900/80 border border-white/10 text-slate-300">
            Scheduler: <strong className="text-cyan-400">{scheduler}</strong>
          </span>
        </div>
      </header>

      <div className="grid grid-cols-12 gap-4">

        {/* ── LEFT SIDEBAR ─────────────────────────────────────────────────── */}
        <aside className="col-span-3 space-y-4">

          {/* Controls */}
          <div className="bg-slate-900/40 border border-white/10 rounded-2xl p-4 space-y-3 backdrop-blur-xl">
            <h3 className="text-sm font-semibold text-slate-100 border-b border-white/10 pb-2">⚙ Simulation Controls</h3>

            <div className="space-y-1">
              <label className="text-[11px] text-slate-400">Scheduler</label>
              <select value={scheduler} onChange={(e) => setScheduler(e.target.value)}
                className="w-full bg-slate-950 border border-white/10 rounded-xl p-2 text-xs text-slate-200 outline-none focus:border-cyan-500">
                <option>MARL</option>
                <option>Single RL</option>
                <option>FCFS</option>
                <option>Round Robin</option>
                <option>Least Loaded</option>
                <option>Random</option>
              </select>
            </div>

            <div className="space-y-1">
              <label className="text-[11px] text-slate-400">Simulation Speed</label>
              <select value={speed} onChange={(e) => setSpeed(e.target.value)}
                className="w-full bg-slate-950 border border-white/10 rounded-xl p-2 text-xs text-slate-200 outline-none focus:border-cyan-500">
                <option>Slow</option>
                <option>Medium</option>
                <option>Fast</option>
              </select>
            </div>

            <div className="grid grid-cols-2 gap-2 pt-1">
              <button onClick={() => { applyScheduler(); post('/start'); }} className="bg-emerald-950/60 border border-emerald-500/40 hover:bg-emerald-900/50 text-emerald-300 font-medium py-2 rounded-xl text-xs flex items-center justify-center gap-1 transition-all">▷ Start</button>
              <button onClick={() => post('/pause')} className="bg-amber-950/60 border border-amber-500/40 hover:bg-amber-900/50 text-amber-300 font-medium py-2 rounded-xl text-xs flex items-center justify-center gap-1 transition-all">⏸ Pause</button>
            </div>
            <button onClick={() => post('/reset')} className="w-full bg-slate-950 border border-white/10 hover:bg-slate-900 text-slate-300 py-2 rounded-xl text-xs flex items-center justify-center gap-1 transition-all">⟳ Reset</button>
          </div>

          {/* System Metrics */}
          <div className="bg-slate-900/40 border border-white/10 rounded-2xl p-4 space-y-2 backdrop-blur-xl">
            <h3 className="text-sm font-semibold text-slate-100 border-b border-white/10 pb-2">📊 System Metrics</h3>
            {[
              ['Completed Tasks', metrics.completed ?? 0],
              ['Running Tasks',   metrics.total_running_tasks ?? 0],
              ['Queued Tasks',    metrics.total_queued_tasks ?? 0],
              ['Avg Memory',      `${(metrics.avg_memory_usage ?? 0).toFixed(1)}%`],
              ['Avg Temperature', `${(metrics.avg_temperature ?? 0).toFixed(1)}°C`],
              ['Total Crashes',   metrics.crashes ?? 0],
              ['MARL Reward',     (metrics.marl_global_reward ?? 0).toFixed(2)],
            ].map(([label, val]) => (
              <div key={label} className="flex justify-between text-xs">
                <span className="text-slate-400">{label}</span>
                <span className="text-slate-200 font-medium tabular-nums">{val}</span>
              </div>
            ))}
          </div>

          {/* Video Queue */}
          <div className="bg-slate-900/40 border border-white/10 rounded-2xl p-4 space-y-2 backdrop-blur-xl">
            <h3 className="text-sm font-semibold text-slate-100 border-b border-white/10 pb-2">
              📂 Video Queue <span className="text-cyan-400 ml-1">{videoQueue.length}</span>
            </h3>
            {videoQueue.length === 0 ? (
              <p className="text-xs text-slate-600 text-center py-2">No videos queued</p>
            ) : (
              <div className="space-y-2 max-h-48 overflow-y-auto">
                {videoQueue.map((t) => (
                  <div key={t.id} className="bg-slate-950/80 rounded-lg p-2 border border-white/5 space-y-1">
                    <div className="flex justify-between items-center">
                      <span className="text-cyan-400 text-[11px] font-mono">{t.id}</span>
                      <span className={`text-[9px] px-1.5 py-0.5 rounded border ${severityColor[t.workload_severity] || 'text-slate-400'}`}>
                        {t.workload_severity}
                      </span>
                    </div>
                    <div className="text-[10px] text-slate-400">{t.resolution} / {t.fps} FPS / {t.duration}s</div>
                    <div className="text-[10px] text-amber-400">{t.memory_required} GB VRAM</div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </aside>

        {/* ── RIGHT SECTION ─────────────────────────────────────────────────── */}
        <div className="col-span-9 space-y-4">

          {/* ── VIDEO WORKLOAD INPUT ───────────────────────────────────────── */}
          <section className="bg-slate-900/40 border border-cyan-500/30 rounded-2xl p-5 space-y-4 backdrop-blur-xl">
            <div className="flex items-center gap-2">
              <span className="text-cyan-400 text-base">🎬</span>
              <h3 className="text-base font-semibold text-slate-100">VIDEO WORKLOAD INPUT</h3>
            </div>

            <div className="grid grid-cols-12 gap-4">
              {/* Drop zone */}
              <div
                ref={dropZoneRef}
                onDragOver={onDragOver}
                onDragLeave={onDragLeave}
                onDrop={onDrop}
                onClick={() => fileInputRef.current?.click()}
                className="col-span-5 border-2 border-dashed border-white/10 rounded-xl p-6 flex flex-col items-center justify-center gap-2 cursor-pointer hover:border-cyan-500/50 transition-all text-center"
              >
                <span className="text-3xl">📁</span>
                <p className="text-xs text-slate-400">
                  Drag & drop a video or <span className="text-cyan-400 underline">browse</span>
                </p>
                <p className="text-[10px] text-slate-600">MP4 · AVI · MOV · MKV · WEBM</p>
                <input ref={fileInputRef} type="file" accept={SUPPORTED} onChange={onFileChange} className="hidden" />
              </div>

              {/* File info + upload */}
              <div className="col-span-7 flex flex-col justify-between space-y-3">
                {uploadedVideo ? (
                  <div className="bg-slate-950/80 rounded-xl p-3 border border-white/5 space-y-1.5 text-xs">
                    <div className="flex justify-between">
                      <span className="text-slate-400">Selected file</span>
                      <span className="text-cyan-400 font-mono truncate max-w-[200px]">{uploadedVideo.name}</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">File size</span>
                      <span className="text-slate-200">{(uploadedVideo.size / (1024 * 1024)).toFixed(2)} MB</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">Status</span>
                      <span className={
                        uploading ? 'text-amber-400 animate-pulse' :
                        'text-slate-400'
                      }>
                        {uploading ? '⏳ Uploading…' : '✅ Ready'}
                      </span>
                    </div>
                  </div>
                ) : (
                  <div className="bg-slate-950/50 rounded-xl p-3 border border-white/5 text-xs text-slate-600 flex items-center justify-center">
                    No file selected
                  </div>
                )}

                <button
                  onClick={handleUpload}
                  disabled={!uploadedVideo || uploading}
                  className="w-full bg-cyan-600/30 border border-cyan-500/40 hover:bg-cyan-600/50 disabled:opacity-40 disabled:cursor-not-allowed text-cyan-300 font-semibold py-2.5 rounded-xl text-sm transition-all flex items-center justify-center gap-2"
                >
                  {uploading ? '⏳ Uploading…' : '🚀 Upload & Schedule'}
                </button>
              </div>
            </div>
          </section>

          {/* ── LIVE VIDEO STREAM + MARL DECISION (side by side) ───────────── */}
          <div className="grid grid-cols-2 gap-4">

            {/* LIVE VIDEO STREAM */}
            <section className="bg-slate-900/40 border border-white/10 rounded-2xl p-4 space-y-3 backdrop-blur-xl">
              <div className="flex items-center gap-2">
                <span className="text-red-500 animate-pulse">●</span>
                <h3 className="text-sm font-semibold text-slate-100">LIVE VIDEO STREAM</h3>
              </div>

              {/* Video preview */}
              {previewUrl ? (
                <video
                  key={previewUrl}
                  src={previewUrl}
                  controls
                  muted
                  autoPlay
                  loop
                  className="w-full rounded-xl border border-white/5 max-h-40 object-cover"
                />
              ) : (
                <div className="w-full h-28 rounded-xl border border-white/5 bg-slate-950/80 flex items-center justify-center text-slate-600 text-xs">
                  No video uploaded
                </div>
              )}

              {/* Metadata table */}
              {currentVideoMeta ? (
                <div className="grid grid-cols-2 gap-1.5 text-[11px]">
                  {[
                    ['File',       currentVideoMeta.filename],
                    ['Resolution', `${currentVideoMeta.width} × ${currentVideoMeta.height}`],
                    ['FPS',        currentVideoMeta.fps],
                    ['Duration',   `${currentVideoMeta.duration} sec`],
                    ['Frames',     currentVideoMeta.frames],
                    ['Codec',      currentVideoMeta.codec],
                    ['Bitrate',    currentVideoMeta.bitrate],
                  ].map(([k, v]) => (
                    <div key={k} className="bg-slate-950/60 p-1.5 rounded-lg border border-white/5 flex flex-col">
                      <span className="text-slate-500 text-[9px] uppercase tracking-wide">{k}</span>
                      <span className="text-slate-200 font-medium truncate">{String(v)}</span>
                    </div>
                  ))}
                </div>
              ) : (
                <p className="text-xs text-slate-600 text-center">Upload a video to see metadata</p>
              )}

              {/* Workload badge */}
              {marlDecision?.task_meta && (
                <div className="flex gap-2">
                  {(() => {
                    const severity = marlDecision.task_meta?.workload_severity ||
                      (marlDecision.task?.workload_severity) || '—';
                    const vram = marlDecision.task?.memory_required ?? marlDecision.task_meta?.memory_required ?? '—';
                    const steps = marlDecision.task?.execution_steps ?? '—';
                    return (
                      <>
                        <div className={`flex-1 text-center rounded-lg border px-2 py-1.5 text-xs font-semibold ${severityColor[severity] || 'text-slate-400 bg-slate-900/50 border-white/5'}`}>
                          Workload: {severity}
                        </div>
                        <div className="flex-1 text-center rounded-lg border border-white/5 bg-slate-950/60 px-2 py-1.5 text-xs">
                          <span className="text-slate-400">VRAM: </span>
                          <span className="text-cyan-400 font-semibold">{typeof vram === 'number' ? vram.toFixed(1) : vram} GB</span>
                        </div>
                        <div className="flex-1 text-center rounded-lg border border-white/5 bg-slate-950/60 px-2 py-1.5 text-xs">
                          <span className="text-slate-400">Steps: </span>
                          <span className="text-amber-400 font-semibold">{steps}</span>
                        </div>
                      </>
                    );
                  })()}
                </div>
              )}
            </section>

            {/* MARL DECISION */}
            <section className="bg-slate-900/40 border border-emerald-500/20 rounded-2xl p-4 space-y-3 backdrop-blur-xl">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <span className="text-emerald-400">🧠</span>
                  <h3 className="text-sm font-semibold text-slate-100">MARL DECISION</h3>
                </div>
                {marlDecision?.status === 'assigned' && (
                  <span className="text-[10px] px-2 py-0.5 rounded-full bg-emerald-500/10 border border-emerald-500/30 text-emerald-400">
                    ASSIGNED
                  </span>
                )}
                {marlDecision?.status === 'queued' && (
                  <span className="text-[10px] px-2 py-0.5 rounded-full bg-amber-500/10 border border-amber-500/30 text-amber-400">
                    QUEUED
                  </span>
                )}
              </div>

              {marlDecision ? (
                <>
                  {/* Selected GPU hero */}
                  <div className="bg-slate-950/80 rounded-xl border border-emerald-500/20 p-3 text-center">
                    <p className="text-[10px] text-slate-500 uppercase tracking-widest">Selected GPU</p>
                    <p className="text-3xl font-black text-emerald-400 mt-1">
                      {marlDecision.selected_gpu ?? '—'}
                    </p>
                    <p className="text-sm text-slate-400 mt-0.5">
                      Score: <span className="text-emerald-400 font-semibold">
                        {typeof marlDecision.decision_score === 'number'
                          ? marlDecision.decision_score.toFixed(4) : '—'}
                      </span>
                    </p>
                  </div>

                  {/* Per-GPU scores */}
                  {marlDecision.gpu_scores && (
                    <div className="space-y-1.5">
                      {Object.entries(marlDecision.gpu_scores).map(([label, score]) => (
                        <ScoreBar
                          key={label}
                          label={label}
                          score={typeof score === 'number' ? score : -99}
                          isSelected={label === marlDecision.selected_gpu}
                        />
                      ))}
                    </div>
                  )}

                  {/* Selected GPU state at decision */}
                  {marlDecision.gpu_state_at_decision && (
                    <div className="grid grid-cols-2 gap-1.5 text-[10px]">
                      {[
                        ['Memory',       `${marlDecision.gpu_state_at_decision.memory_pct}%`],
                        ['Temperature',  `${marlDecision.gpu_state_at_decision.temperature}°C`],
                        ['Queue',        marlDecision.gpu_state_at_decision.queue],
                        ['Fragmentation',`${marlDecision.gpu_state_at_decision.fragmentation}%`],
                      ].map(([k, v]) => (
                        <div key={k} className="bg-slate-950/60 p-1.5 rounded-lg border border-white/5">
                          <span className="text-slate-500 block">{k}</span>
                          <span className="text-slate-200 font-medium">{v}</span>
                        </div>
                      ))}
                    </div>
                  )}

                  {marlDecision.reason && (
                    <p className="text-[10px] text-amber-400 bg-amber-500/5 border border-amber-500/20 rounded-lg p-2">
                      ⚠ {marlDecision.reason}
                    </p>
                  )}
                </>
              ) : (
                <div className="flex flex-col items-center justify-center h-32 text-slate-600 text-xs space-y-1">
                  <span className="text-2xl">🎯</span>
                  <p>Upload a video to see the MARL decision</p>
                </div>
              )}
            </section>
          </div>

          {/* ── GPU CLUSTER PULSE ─────────────────────────────────────────── */}
          <section className="bg-slate-900/40 border border-white/10 rounded-2xl p-4 space-y-3 backdrop-blur-xl">
            <div className="flex justify-between items-center">
              <h3 className="text-sm font-semibold text-slate-100">⚡ GPU CLUSTER — 4× Simulated GPUs (8 GB each)</h3>
              <span className="text-[10px] text-slate-500">Live telemetry</span>
            </div>

            <div className="grid grid-cols-4 gap-3">
              {gpus.map((gpu) => {
                const sc = statusColor(gpu);
                const sl = statusLabel(gpu);
                const isSelected = marlDecision?.selected_gpu === `GPU ${gpu.id}`;
                return (
                  <div key={gpu.id} className={`bg-slate-950/90 border rounded-xl p-3 space-y-2.5 transition-all duration-500 ${
                    isSelected ? 'border-emerald-500/50 ring-1 ring-emerald-500/30' : 'border-white/5'
                  }`}>
                    {/* Header */}
                    <div className="flex justify-between items-center">
                      <span className="font-bold text-slate-200 text-sm">GPU {gpu.id}</span>
                      {isSelected && <span className="text-[9px] text-emerald-400">▲ ASSIGNED</span>}
                    </div>

                    {/* Status badge */}
                    <span className={`inline-block text-[9px] px-2 py-0.5 rounded-full border ${sc}`}>{sl}</span>

                    {/* Memory */}
                    <div className="space-y-0.5">
                      <div className="flex justify-between text-[10px] text-slate-400">
                        <span>Memory</span>
                        <span className="tabular-nums">{(gpu.memory ?? 0).toFixed(1)}%</span>
                      </div>
                      {bar(gpu.memory, gpu.memory > 80 ? 'bg-red-500' : gpu.memory > 60 ? 'bg-amber-500' : 'bg-cyan-500')}
                    </div>

                    {/* Utilization */}
                    <div className="space-y-0.5">
                      <div className="flex justify-between text-[10px] text-slate-400">
                        <span>Utilization</span>
                        <span className="tabular-nums">{gpu.utilization ?? 0}%</span>
                      </div>
                      {bar(gpu.utilization, 'bg-violet-500')}
                    </div>

                    {/* Sub-metrics grid */}
                    <div className="grid grid-cols-2 gap-1 text-[10px]">
                      <div className="bg-slate-900/80 p-1.5 rounded-lg border border-white/5">
                        <span className="text-slate-500 block">Temp</span>
                        <span className={`font-medium ${tempColor(gpu.temperature)}`}>{gpu.temperature}°C</span>
                      </div>
                      <div className="bg-slate-900/80 p-1.5 rounded-lg border border-white/5">
                        <span className="text-slate-500 block">Queue</span>
                        <span className="font-medium text-slate-200">{gpu.queue_length}</span>
                      </div>
                      <div className="bg-slate-900/80 p-1.5 rounded-lg border border-white/5">
                        <span className="text-slate-500 block">Running</span>
                        <span className="font-medium text-slate-200">{gpu.running_tasks}</span>
                      </div>
                      <div className="bg-slate-900/80 p-1.5 rounded-lg border border-white/5">
                        <span className="text-slate-500 block">Done</span>
                        <span className="font-medium text-emerald-400">{gpu.completed_tasks}</span>
                      </div>
                    </div>

                    {/* Fragmentation */}
                    <div className="space-y-0.5">
                      <div className="flex justify-between text-[10px] text-slate-400">
                        <span>Fragmentation</span>
                        <span>{(gpu.fragmentation ?? 0).toFixed(1)}%</span>
                      </div>
                      {bar(gpu.fragmentation, 'bg-rose-600')}
                    </div>

                    {/* Crash / cooldown */}
                    {(gpu.crashed || gpu.cooldown > 0) && (
                      <div className="text-[10px] text-red-400 bg-red-500/10 border border-red-500/20 rounded-lg p-1.5 text-center">
                        {gpu.crashed ? '💥 CRASHED' : `❄ COOLDOWN: ${gpu.cooldown} steps`}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </section>

          {/* ── EVENT LOG ─────────────────────────────────────────────────── */}
          <section className="bg-slate-900/40 border border-white/10 rounded-2xl p-4 space-y-2 backdrop-blur-xl">
            <h3 className="text-sm font-semibold text-slate-100">📋 Event Log</h3>
            <div className="h-36 bg-slate-950/90 rounded-xl p-3 border border-white/5 font-mono text-[11px] overflow-y-auto space-y-1">
              {logs.map((log, i) => (
                <div key={i} className="flex gap-2">
                  <span className="text-slate-600 shrink-0">[{log.time}]</span>
                  <span className={
                    log.type === 'success' ? 'text-emerald-400' :
                    log.type === 'warning' ? 'text-amber-400' :
                    log.type === 'error'   ? 'text-red-400' :
                                             'text-slate-400'
                  }>{log.message}</span>
                </div>
              ))}
            </div>
          </section>

        </div>
      </div>
    </div>
  );
}