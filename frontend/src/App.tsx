import { useEffect, useMemo, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { FileUp, FolderOpen, HardDrive, Languages, LoaderCircle, Moon, RefreshCw, Search, Settings2, Sun, Trash2, X, Zap } from "lucide-react";
import * as Tooltip from "@radix-ui/react-tooltip";
import { api, subscribeEvents } from "./api";
import { GridCanvas, PoseChart, Trajectory3D } from "./charts";
import { useAppStore, type Workspace } from "./store";
import type { GridMetadata, JobEvent, PoseSeries, Settings, TopicInfo } from "./types";
import i18next from "./i18n";

const nav: Array<{ id: Workspace; key: string }> = [
  { id: "overview", key: "overview" }, { id: "transform", key: "transform" },
  { id: "pose", key: "pose" }, { id: "mapping", key: "mapping" }, { id: "logs", key: "logs" },
];

function Pill({ children, tone = "neutral" }: { children: React.ReactNode; tone?: "neutral" | "success" | "danger" }) {
  return <span className={`pill pill-${tone}`}>{children}</span>;
}

function IconButton({ label, onClick, children, disabled = false }: { label: string; onClick?: () => void; children: React.ReactNode; disabled?: boolean }) {
  return <Tooltip.Root><Tooltip.Trigger asChild><button className="icon-button" onClick={onClick} disabled={disabled} aria-label={label}>{children}</button></Tooltip.Trigger><Tooltip.Portal><Tooltip.Content className="tooltip">{label}<Tooltip.Arrow /></Tooltip.Content></Tooltip.Portal></Tooltip.Root>;
}

function Topbar() {
  const bag = useAppStore((state) => state.bag);
  const settings = useAppStore((state) => state.settings);
  const setBag = useAppStore((state) => state.setBag);
  const setJob = useAppStore((state) => state.setJob);
  const activeJob = useAppStore((state) => state.activeJob);
  const queryClient = useQueryClient();
  const patchSettings = useAppStore((state) => state.patchSettings);
  const [opening, setOpening] = useState(false);

  async function waitForJob(id: string) {
    setJob({ job_id: id, stage: "csv", status: "running", current: 0, total: 0, message: "开始处理", type: "job.progress" });
    while (true) {
      const job = await api.job(id);
      setJob(job);
      if (["completed", "failed", "cancelled"].includes(job.status)) {
        if (job.status === "completed" && job.result?.ready) {
          setBag(job.result as typeof bag);
          await queryClient.invalidateQueries({ queryKey: ["topics"] });
        }
        return;
      }
      await new Promise((resolve) => window.setTimeout(resolve, 350));
    }
  }

  async function openBag(force = false) {
    setOpening(true);
    try {
      let path: string | null = null;
      try {
        const dialog = await import("@tauri-apps/plugin-dialog");
        const chosen = await dialog.open({ multiple: false, filters: [{ name: "ROS bag", extensions: ["bag"] }] });
        path = typeof chosen === "string" ? chosen : null;
      } catch {
        path = window.prompt("请输入 ROS bag 文件的绝对路径");
      }
      if (!path) return;
      const result = await api.openBag(path, force, settings?.cache_dir || undefined);
      await waitForJob(result.job_id);
    } catch (error) {
      setJob({ job_id: "open", stage: "csv", status: "failed", current: 0, total: 0, message: "加载失败", type: "job.failed", error: String(error) });
    } finally { setOpening(false); }
  }

  async function chooseCache() {
    try {
      const dialog = await import("@tauri-apps/plugin-dialog");
      const selected = await dialog.open({ directory: true, multiple: false });
      if (typeof selected === "string") { await api.updateSettings({ cache_dir: selected }); patchSettings({ cache_dir: selected }); }
    } catch { /* Browser development mode has no native directory picker. */ }
  }

  async function clearCache() {
    if (!bag.ready || !window.confirm("清理当前 CSV 缓存？原始 bag 文件不会被删除。")) return;
    await api.clearCache();
    setBag({ ready: false, cache_dir: "", topics: [] });
    await queryClient.invalidateQueries({ queryKey: ["bag"] });
  }

  async function cancel() {
    if (activeJob?.job_id) await api.cancelJob(activeJob.job_id);
  }

  const progress = activeJob && activeJob.total > 0 ? Math.round(activeJob.current / activeJob.total * 100) : 0;
  return <header className="topbar">
    <div className="brand"><div className="brand-mark">R</div><div><strong>ROS Data Tools</strong><span>v5.0 alpha</span></div></div>
    <div className="toolbar-group">
      <button className="primary-button" onClick={() => void openBag()} disabled={opening || activeJob?.status === "running"}><FolderOpen size={16} />{opening ? "..." : i18next.t("openBag")}</button>
      <button className="cache-indicator cache-button" onClick={() => void chooseCache()} title={i18next.t("changeCache")}><HardDrive size={15} /><span>{bag.ready ? bag.cache_dir || i18next.t("cache") : i18next.t("noBag")}</span></button>
      {bag.ready && <><button className="secondary-button compact-button" onClick={() => void openBag(true)} disabled={opening || activeJob?.status === "running"}><RefreshCw size={14} />{i18next.t("forceRebuild")}</button><IconButton label={i18next.t("clearCache")} onClick={() => void clearCache()}><Trash2 size={16} /></IconButton></>}
    </div>
    <div className="toolbar-group toolbar-right">
      {activeJob && activeJob.status === "running" && <div className="job-strip"><LoaderCircle size={15} className="spin" /><span>{activeJob.message || activeJob.stage}</span><div className="progress"><i style={{ width: `${progress}%` }} /></div><IconButton label="取消任务" onClick={() => void cancel()}><X size={16} /></IconButton></div>}
      <IconButton label={i18next.t("switchTheme")} onClick={() => patchSettings({ theme: settings?.theme === "dark" ? "light" : "dark" })}>{settings?.theme === "dark" ? <Sun size={17} /> : <Moon size={17} />}</IconButton><IconButton label={i18next.t("switchLanguage")} onClick={() => patchSettings({ language: settings?.language === "en-US" ? "zh-CN" : "en-US" })}><Languages size={17} /></IconButton><IconButton label={i18next.t("settings")}><Settings2 size={17} /></IconButton>
    </div>
  </header>;
}

function TopicSidebar() {
  const topics = useAppStore((state) => state.topics);
  const selected = useAppStore((state) => state.selectedTopics);
  const filter = useAppStore((state) => state.filter);
  const setFilter = useAppStore((state) => state.setFilter);
  const toggle = useAppStore((state) => state.toggleTopic);
  const filtered = topics.filter((item) => `${item.name} ${item.msg_type} ${item.frame_ids.join(" ")}`.toLowerCase().includes(filter.toLowerCase()));
  return <aside className="sidebar">
    <div className="sidebar-heading"><div><span className="eyebrow">TOPICS</span><h2>{i18next.t("topics")}</h2></div><Pill>{topics.length}</Pill></div>
    <label className="search-box"><Search size={16} /><input value={filter} onChange={(event) => setFilter(event.target.value)} placeholder={i18next.t("filterTopics")} /></label>
    <div className="topic-list">
      {filtered.map((topic) => <label className={`topic-row ${selected.includes(topic.name) ? "selected" : ""}`} key={topic.name}>
        <input type="checkbox" checked={selected.includes(topic.name)} onChange={() => toggle(topic.name)} />
        <span className="topic-copy"><strong title={topic.name}>{topic.name}</strong><small>{topic.msg_type}</small></span>
        <span className="topic-meta"><b>{topic.message_count.toLocaleString()}</b><small>{topic.frame_ids[0] || "-"}</small></span>
      </label>)}
      {!filtered.length && <EmptyState title={i18next.t("noMatchingTopics")} body={i18next.t("noMatchingTopicsBody")} compact />}
    </div>
    <div className="sidebar-footer"><span>{i18next.t("selected")}</span><strong>{selected.length}</strong><span>{i18next.t("topicUnit")}</span></div>
  </aside>;
}

function EmptyState({ title, body, compact = false }: { title: string; body: string; compact?: boolean }) {
  return <div className={`empty-state ${compact ? "compact" : ""}`}><div className="empty-icon"><FileUp size={compact ? 17 : 22} /></div><strong>{title}</strong><span>{body}</span></div>;
}

function OverviewPanel() {
  const bag = useAppStore((state) => state.bag);
  const topics = useAppStore((state) => state.topics);
  const pointclouds = topics.filter((item) => item.msg_type.includes("PointCloud2"));
  const poses = topics.filter((item) => item.msg_type.includes("Pose") || item.msg_type.includes("Odometry") || item.msg_type.includes("Path"));
  if (!bag.ready) return <EmptyState title={i18next.t("overviewStart")} body={i18next.t("overviewStartBody")} />;
  return <section className="workspace-panel"><div className="panel-title"><div><span className="eyebrow">WORKSPACE / OVERVIEW</span><h1>数据概览</h1><p>{bag.path}</p></div><Pill tone="success">{bag.cache_reused ? "复用缓存" : "已生成缓存"}</Pill></div>
    <div className="stat-grid"><div className="stat"><span>话题总数</span><strong>{topics.length}</strong><small>已写入 CSV</small></div><div className="stat"><span>点云话题</span><strong>{pointclouds.length}</strong><small>可用于建图和转换</small></div><div className="stat"><span>位姿话题</span><strong>{poses.length}</strong><small>可用于轨迹分析</small></div><div className="stat"><span>读取后端</span><strong>{bag.backend || "-"}</strong><small>当前会话</small></div></div>
    <div className="overview-grid"><div className="info-section"><div className="section-heading"><h3>当前会话</h3><IconButton label="刷新数据"><RefreshCw size={15} /></IconButton></div><dl className="detail-list"><div><dt>缓存目录</dt><dd>{bag.cache_dir || "默认目录"}</dd></div><div><dt>完整路径</dt><dd>{bag.path}</dd></div></dl></div><div className="info-section"><div className="section-heading"><h3>下一步</h3></div><div className="quick-actions"><button onClick={() => useAppStore.getState().setWorkspace("transform")}><Zap size={16} />检查坐标转换</button><button onClick={() => useAppStore.getState().setWorkspace("pose")}><FileUp size={16} />分析位姿和参考轨迹</button><button onClick={() => useAppStore.getState().setWorkspace("mapping")}><HardDrive size={16} />生成占据网格</button></div></div></div>
  </section>;
}

function TransformPanel() {
  const selected = useAppStore((state) => state.selectedTopics).filter((name) => useAppStore.getState().topics.find((item) => item.name === name)?.msg_type.includes("PointCloud2"));
  const [target, setTarget] = useState("");
  const [frames, setFrames] = useState<string[]>([]);
  const [diagnostic, setDiagnostic] = useState("尚未验证坐标关系");
  const [rules, setRules] = useState<Array<Record<string, unknown>>>([]);
  useEffect(() => { void api.tfGraph().then((value) => { setFrames(value.frames); if (!target && value.frames.length) setTarget(value.frames[0]); }).catch((error) => setDiagnostic(String(error))); }, []);
  async function validate() { try { await api.validateTransform({ target_frame: target, topics: selected, rules }); setDiagnostic("坐标关系验证通过"); } catch (error) { setDiagnostic(String(error)); } }
  async function run() { try { const result = await api.runTransform({ target_frame: target, topics: selected, rules }); useAppStore.getState().setJob({ job_id: result.job_id, stage: "transform", status: "running", current: 0, total: selected.length, message: "开始转换", type: "job.progress" }); setDiagnostic("转换任务已提交"); } catch (error) { setDiagnostic(String(error)); } }
  return <section className="workspace-panel"><div className="panel-title"><div><span className="eyebrow">WORKSPACE / TRANSFORMS</span><h1>坐标转换</h1><p>以 TF 图为基础，对选中的 PointCloud2 话题进行分块转换。</p></div><Pill>{selected.length} 个点云话题</Pill></div>
    <div className="form-grid"><label><span>目标坐标系</span><select value={target} onChange={(event) => setTarget(event.target.value)}><option value="">选择目标坐标系</option>{frames.map((frame) => <option key={frame}>{frame}</option>)}</select></label><div className="button-row"><button className="secondary-button" onClick={() => void validate()} disabled={!target || !selected.length}><RefreshCw size={15} />验证关系</button><button className="primary-button" onClick={() => void run()} disabled={!target || !selected.length}><Zap size={15} />执行转换</button></div></div>
    <div className="split-section"><div><div className="section-heading"><h3>TF 关系</h3><Pill>{frames.length} 帧</Pill></div><div className="frame-cloud">{frames.map((frame) => <span key={frame}>{frame}</span>)}</div></div><div><div className="section-heading"><h3>手动规则</h3><button className="text-button" onClick={() => setRules([...rules, { topic: selected[0] || "", source_frame: "", target_frame: target, mode: "override", enabled: true, tx: 0, ty: 0, tz: 0, roll: 0, pitch: 0, yaw: 0 }])}>+ 添加规则</button></div>{rules.map((rule, index) => <div className="rule-row" key={index}><span>{String(rule.topic || "未选择话题")}</span><select value={String(rule.mode)} onChange={(event) => setRules(rules.map((item, i) => i === index ? { ...item, mode: event.target.value } : item))}><option value="override">覆盖 TF</option><option value="append">TF 后追加</option></select><IconButton label="删除规则" onClick={() => setRules(rules.filter((_, i) => i !== index))}><Trash2 size={15} /></IconButton></div>)}</div></div>
    <div className="diagnostic"><span>诊断</span><p>{diagnostic}</p></div>
  </section>;
}

function PosePanel() {
  const topics = useAppStore((state) => state.topics).filter((item) => /Pose|Odometry|Path/.test(item.msg_type));
  const settings = useAppStore((state) => state.settings);
  const patchSettings = useAppStore((state) => state.patchSettings);
  const reference = useAppStore((state) => state.reference);
  const setReference = useAppStore((state) => state.setReference);
  const [topic, setTopic] = useState(topics[0]?.name || "");
  const [actual, setActual] = useState<PoseSeries>();
  const [status, setStatus] = useState("选择话题后加载位姿数据");
  const [xmlPath, setXmlPath] = useState(settings?.reference_xml_path || "");
  const [currentTime, setCurrentTime] = useState(0);
  const [offsetPage, setOffsetPage] = useState(0);
  useEffect(() => { if (!topic && topics[0]) setTopic(topics[0].name); }, [topics, topic]);
  useEffect(() => { if (topic) void api.pose(topic).then((value) => { setActual(value); setCurrentTime(value.timestamp[value.timestamp.length - 1] || 0); setStatus(`已加载 ${value.total_points.toLocaleString()} 个位姿点`); }).catch((error) => setStatus(String(error))); }, [topic]);
  async function loadReference(source: "topic" | "xml") {
    try {
      const payload = source === "topic" ? { source, topic } : { source, xml_path: xmlPath };
      const value = await api.loadReference(payload); setReference(value); patchSettings({ reference_source: source, reference_topic: topic, reference_xml_path: xmlPath }); setStatus("参考轨迹已加载");
    } catch (error) { setStatus(String(error)); }
  }
  async function chooseXml() {
    try { const dialog = await import("@tauri-apps/plugin-dialog"); const value = await dialog.open({ filters: [{ name: "Trajectory XML", extensions: ["xml"] }] }); if (typeof value === "string") { setXmlPath(value); patchSettings({ reference_xml_path: value }); } } catch { const value = window.prompt("请输入参考轨迹 XML 路径", xmlPath); if (value) setXmlPath(value); }
  }
  async function updatePointOffset(index: number, value: number) {
    if (!reference || !Number.isFinite(value)) return;
    const offsets = [...reference.offsets]; offsets[index] = value;
    try { setReference(await api.updateReference(offsets)); setStatus(`已更新第 ${index + 1} 个点的时间微调`); }
    catch (error) { setStatus(String(error)); }
  }
  const referenceCurrent = useMemo(() => {
    if (!reference?.timestamp.length || !actual?.timestamp.length) return undefined;
    const offset = settings?.reference_time_offset || 0;
    const query = reference.source.source === "xml" ? currentTime - reference.source.bag_start + offset : currentTime + offset;
    const times = reference.timestamp;
    if (query < times[0] || query > times[times.length - 1]) return undefined;
    let upper = times.findIndex((value) => value >= query); if (upper < 0) upper = times.length - 1;
    const lower = Math.max(0, upper - 1); const span = times[upper] - times[lower]; const ratio = span > 0 ? (query - times[lower]) / span : 0;
    const xyz = (["x", "y", "z"] as const).map((axis) => reference[axis][lower] + ratio * (reference[axis][upper] - reference[axis][lower]));
    return { t: currentTime, xyz };
  }, [reference, actual, currentTime, settings?.reference_time_offset]);
  const actualVisible = useMemo(() => {
    if (!actual) return undefined;
    const indices = actual.timestamp.map((time, index) => time <= currentTime ? index : -1).filter((index) => index >= 0);
    const pick = (values: number[]) => indices.map((index) => values[index]);
    return { ...actual, timestamp: pick(actual.timestamp), x: pick(actual.x), y: pick(actual.y), z: pick(actual.z), roll: pick(actual.roll), pitch: pick(actual.pitch), yaw: pick(actual.yaw), total_points: actual.total_points, sampled_points: indices.length };
  }, [actual, currentTime]);
  const referenceChart = useMemo(() => {
    if (!reference) return undefined;
    if (reference.source.source !== "xml") return reference;
    return { ...reference, timestamp: reference.timestamp.map((time) => time + reference.source.bag_start) };
  }, [reference]);
  const offsetStart = offsetPage * 100;
  const visibleOffsets = reference?.point_times.slice(offsetStart, offsetStart + 100) || [];
  return <section className="workspace-panel"><div className="panel-title"><div><span className="eyebrow">WORKSPACE / POSE</span><h1>位姿分析</h1><p>实际轨迹按当前话题显示，参考轨迹保持完整并共享时间对齐设置。</p></div><Pill tone={actual ? "success" : "neutral"}>{status}</Pill></div>
    <div className="control-card"><div className="form-grid three"><label><span>实际轨迹话题</span><select value={topic} onChange={(event) => setTopic(event.target.value)}><option value="">选择位姿话题</option>{topics.map((item) => <option key={item.name}>{item.name}</option>)}</select></label><label><span>参考来源</span><select value={settings?.reference_source || "topic"} onChange={(event) => patchSettings({ reference_source: event.target.value as "topic" | "xml" })}><option value="topic">指定话题</option><option value="xml">XML 文件</option></select></label><label><span>参考时间偏移 (s)</span><input type="number" step="0.01" value={settings?.reference_time_offset || 0} onChange={(event) => patchSettings({ reference_time_offset: Number(event.target.value) })} /></label></div><div className="button-row"><button className="secondary-button" onClick={() => void loadReference("topic")}><RefreshCw size={15} />读取话题参考</button><button className="secondary-button" onClick={() => void chooseXml()}><FolderOpen size={15} />选择 XML</button><button className="primary-button" onClick={() => void loadReference("xml")} disabled={!xmlPath}><FileUp size={15} />加载 XML 参考</button><label className="switch"><input type="checkbox" checked={settings?.pose_show_reference_curve ?? true} onChange={(event) => patchSettings({ pose_show_reference_curve: event.target.checked })} /><span>显示参考轨迹</span></label></div><small className="path-hint">{xmlPath || "未选择 XML 文件"}</small></div>
    {actual && <div className="time-control"><span>当前时间</span><input type="range" min={actual.timestamp[0]} max={actual.timestamp[actual.timestamp.length - 1]} step="0.01" value={currentTime} onChange={(event) => setCurrentTime(Number(event.target.value))} /><strong>{currentTime.toFixed(3)} s</strong><Pill tone={referenceCurrent ? "success" : "neutral"}>{referenceCurrent ? `参考位置 ${referenceCurrent.xyz.map((v) => v.toFixed(2)).join(", ")}` : "参考时间超出范围"}</Pill></div>}
    {reference && <div className="reference-table"><div className="section-heading"><h3>逐点时间微调</h3><div className="button-row"><button className="text-button" disabled={offsetPage === 0} onClick={() => setOffsetPage(Math.max(0, offsetPage - 1))}>上一页</button><span>{offsetPage + 1} / {Math.max(1, Math.ceil(reference.point_times.length / 100))}</span><button className="text-button" disabled={offsetStart + 100 >= reference.point_times.length} onClick={() => setOffsetPage(offsetPage + 1)}>下一页</button></div></div><div className="offset-table"><div className="offset-head"><span>#</span><span>原始 t</span><span>微调 (s)</span><span>对齐 t</span></div>{visibleOffsets.map((time, row) => { const index = offsetStart + row; const offset = reference.offsets[index] || 0; return <div className="offset-row" key={index}><span>{index + 1}</span><span>{time.toFixed(6)}</span><input type="number" step="0.001" defaultValue={offset} onBlur={(event) => void updatePointOffset(index, Number(event.target.value))} /><span>{(time + offset).toFixed(6)}</span></div>; })}</div></div>}
    <div className="chart-card"><div className="section-heading"><h3>位置时间曲线</h3><span className="legend-note"><i className="legend-blue" />实际 <i className="legend-red" />参考</span></div><PoseChart actual={actualVisible} reference={settings?.pose_show_reference_curve ? referenceChart : undefined} referenceCurrent={referenceCurrent} /></div>
    <div className="chart-card"><div className="section-heading"><h3>3D轨迹</h3><span className="legend-note">拖动旋转，滚轮缩放</span></div><Trajectory3D actual={actualVisible} reference={settings?.pose_show_reference_curve ? reference : undefined} referenceCurrent={referenceCurrent?.xyz} /></div>
  </section>;
}

function MappingPanel() {
  const topics = useAppStore((state) => state.topics).filter((item) => item.msg_type.includes("PointCloud2"));
  const poseTopics = useAppStore((state) => state.topics).filter((item) => /Pose|Odometry|Path/.test(item.msg_type));
  const settings = useAppStore((state) => state.settings);
  const patchSettings = useAppStore((state) => state.patchSettings);
  const reference = useAppStore((state) => state.reference);
  const [topic, setTopic] = useState(topics[0]?.name || ""); const [variant, setVariant] = useState("raw"); const [mapType, setMapType] = useState<"global" | "local">("global"); const [metadata, setMetadata] = useState<GridMetadata>(); const [resolution, setResolution] = useState(0.1); const [center, setCenter] = useState([0, 0]); const [status, setStatus] = useState("尚未生成地图");
  const [poseTopic, setPoseTopic] = useState(poseTopics[0]?.name || "");
  const [actual, setActual] = useState<PoseSeries>();
  useEffect(() => { if (!topic && topics[0]) setTopic(topics[0].name); }, [topics, topic]);
  useEffect(() => { if (!poseTopic && poseTopics[0]) setPoseTopic(poseTopics[0].name); }, [poseTopics, poseTopic]);
  useEffect(() => {
    if (!poseTopic) return;
    void api.pose(poseTopic).then(setActual).catch(() => setActual(undefined));
  }, [poseTopic]);
  async function build() { try { setStatus("正在生成..."); const payload = { topic, variant, config: { resolution, occupancy_threshold: 3, use_raycast: true, local_range: 10 }, center: mapType === "local" ? center : undefined }; const result = mapType === "local" ? await api.buildLocal(payload) : await api.buildGlobal(payload); let job: JobEvent; do { job = await api.job(result.job_id); await new Promise((resolve) => window.setTimeout(resolve, 250)); } while (!["completed", "failed", "cancelled"].includes(job.status)); if (job.status !== "completed") throw new Error(job.error || "地图任务失败"); const value = await api.mapMetadata(String(job.result)); setMetadata(value); setStatus(`地图已生成，${value.width} × ${value.height}`); } catch (error) { setStatus(String(error)); } }
  const referenceCurrent = useMemo(() => {
    if (!reference?.timestamp.length || !actual?.timestamp.length) return undefined;
    const actualTime = actual.timestamp[actual.timestamp.length - 1];
    const query = reference.source.source === "xml"
      ? actualTime - reference.source.bag_start + (settings?.reference_time_offset || 0)
      : actualTime + (settings?.reference_time_offset || 0);
    const times = reference.timestamp;
    if (query < times[0] || query > times[times.length - 1]) return undefined;
    const upper = Math.max(0, times.findIndex((value) => value >= query));
    const lower = Math.max(0, upper - 1);
    const span = times[upper] - times[lower];
    const ratio = span > 0 ? (query - times[lower]) / span : 0;
    return (["x", "y", "z"] as const).map((axis) => reference[axis][lower] + ratio * (reference[axis][upper] - reference[axis][lower]));
  }, [actual, reference, settings?.reference_time_offset]);
  const showMap = mapType === "global" || (settings?.show_local_grid ?? true);
  return <section className="workspace-panel"><div className="panel-title"><div><span className="eyebrow">WORKSPACE / MAPPING</span><h1>建图</h1><p>完整点云在 Python 侧分块计算，浏览器只接收当前地图栅格。</p></div><Pill tone={metadata ? "success" : "neutral"}>{status}</Pill></div>
    <div className="control-card"><div className="form-grid four"><label><span>点云话题</span><select value={topic} onChange={(event) => setTopic(event.target.value)}><option value="">选择点云话题</option>{topics.map((item) => <option key={item.name}>{item.name}</option>)}</select></label><label><span>数据源</span><select value={variant} onChange={(event) => setVariant(event.target.value)}><option value="raw">原始 CSV</option><option value="transformed">转换 CSV</option></select></label><label><span>地图类型</span><select value={mapType} onChange={(event) => setMapType(event.target.value as "global" | "local")}><option value="global">全局地图</option><option value="local">局部地图</option></select></label><label><span>分辨率 (m)</span><input type="number" min="0.01" max="5" step="0.01" value={resolution} onChange={(event) => setResolution(Number(event.target.value))} /></label></div><div className="form-grid four"><label><span>中心 X</span><input type="number" value={center[0]} onChange={(event) => setCenter([Number(event.target.value), center[1]])} /></label><label><span>中心 Y</span><input type="number" value={center[1]} onChange={(event) => setCenter([center[0], Number(event.target.value)])} /></label><label><span>轨迹话题</span><select value={poseTopic} onChange={(event) => setPoseTopic(event.target.value)}><option value="">不显示轨迹</option>{poseTopics.map((item) => <option key={item.name}>{item.name}</option>)}</select></label><label className="switch"><input type="checkbox" checked={settings?.show_current_position ?? true} onChange={(event) => patchSettings({ show_current_position: event.target.checked })} /><span>显示无人机当前位置</span></label></div><div className="form-grid four"><label className="switch"><input type="checkbox" checked={settings?.show_actual ?? true} onChange={(event) => patchSettings({ show_actual: event.target.checked })} /><span>显示实际轨迹</span></label><label className="switch"><input type="checkbox" checked={settings?.show_expected ?? true} onChange={(event) => patchSettings({ show_expected: event.target.checked })} /><span>显示参考轨迹</span></label><label className="switch"><input type="checkbox" checked={settings?.show_local_grid ?? true} onChange={(event) => patchSettings({ show_local_grid: event.target.checked })} /><span>显示局部网格</span></label></div><div className="button-row"><button className="primary-button" onClick={() => void build()} disabled={!topic}><Zap size={15} />生成地图</button><span className="hint">占据黑色 · 空闲白色 · 未知灰色</span></div></div>
    {metadata && showMap ? <div className="map-card"><div className="section-heading"><h3>{mapType === "global" ? "全局" : "局部"}占据网格</h3><span>{metadata.statistics.occupancy_rate?.toFixed?.(1) ?? "-"}% occupied</span></div><GridCanvas metadata={metadata} overlay={{ actual, reference, referenceCurrent, showActual: settings?.show_actual ?? true, showReference: settings?.show_expected ?? true, showCurrentPosition: settings?.show_current_position ?? true }} /></div> : metadata && !showMap ? <EmptyState title="局部地图已生成但显示已关闭" body="打开“显示局部网格”即可恢复查看，地图无需重新计算。" /> : <EmptyState title="地图尚未生成" body="选择点云话题和参数后开始构建。" />}
  </section>;
}

function LogsPanel() {
  const { data } = useQuery({ queryKey: ["logs"], queryFn: api.logs, refetchInterval: 2000 });
  return <section className="workspace-panel"><div className="panel-title"><div><span className="eyebrow">WORKSPACE / LOGS</span><h1>日志</h1><p>后台任务和数据诊断会持续写入这里。</p></div><Pill>{data?.total ?? 0} 条</Pill></div><div className="log-list">{data?.items.map((item, index) => <div className={`log-line log-${item.level}`} key={`${index}-${item.message}`}><span>{item.level}</span><p>{item.message}</p></div>) ?? <EmptyState title="暂无日志" body="执行任务后，诊断信息会出现在这里。" compact />}</div></section>;
}

export default function App() {
  const workspace = useAppStore((state) => state.workspace);
  const setWorkspace = useAppStore((state) => state.setWorkspace);
  const setBag = useAppStore((state) => state.setBag);
  const setTopics = useAppStore((state) => state.setTopics);
  const setSettings = useAppStore((state) => state.setSettings);
  const settings = useAppStore((state) => state.settings);
  const setJob = useAppStore((state) => state.setJob);
  const queryClient = useQueryClient();
  const bagQuery = useQuery({ queryKey: ["bag"], queryFn: api.currentBag, refetchInterval: 1500 });
  const topicQuery = useQuery({ queryKey: ["topics"], queryFn: () => api.topics(useAppStore.getState().filter), enabled: !!bagQuery.data?.ready });
  useEffect(() => { if (bagQuery.data) setBag(bagQuery.data); }, [bagQuery.data, setBag]);
  useEffect(() => { if (topicQuery.data) setTopics(topicQuery.data.items); }, [topicQuery.data, setTopics]);
  useEffect(() => { void api.settings().then(setSettings).catch(() => undefined); }, [setSettings]);
  useEffect(() => {
    if (!settings) return;
    const timer = window.setTimeout(() => { void api.updateSettings(settings).catch(() => undefined); }, 250);
    return () => window.clearTimeout(timer);
  }, [settings]);
  useEffect(() => {
    if (!settings) return;
    void i18next.changeLanguage(settings.language);
    document.documentElement.dataset.theme = settings.theme === "system"
      ? (window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light") : settings.theme;
  }, [settings?.language, settings?.theme]);
  useEffect(() => subscribeEvents((event) => { setJob(event); if (event.status === "completed") { void queryClient.invalidateQueries({ queryKey: ["bag"] }); void queryClient.invalidateQueries({ queryKey: ["topics"] }); } }), [queryClient, setJob]);
  const panel = workspace === "overview" ? <OverviewPanel /> : workspace === "transform" ? <TransformPanel /> : workspace === "pose" ? <PosePanel /> : workspace === "mapping" ? <MappingPanel /> : <LogsPanel />;
  return <Tooltip.Provider delayDuration={350}><div className="app-shell"><Topbar /><div className="app-body"><TopicSidebar /><main className="main-area"><nav className="workspace-nav">{nav.map((item) => <button key={item.id} className={workspace === item.id ? "active" : ""} onClick={() => setWorkspace(item.id)}>{i18next.t(item.key)}</button>)}</nav>{panel}</main></div></div></Tooltip.Provider>;
}
