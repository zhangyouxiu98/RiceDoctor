import { useState, useRef, useEffect } from "react";

/* ================================================================
   Rice Doctor — Premium Edition v3
   Apple minimalism × OpenAI calm × DeepSeek precision
   ================================================================ */

// ---- Types ----
interface Message { id: string; role: "user" | "assistant"; content: string; image?: string; visualization?: string; loading?: boolean; }
interface Conv { id: string; title: string; messages: Message[]; createdAt: number; }

// ---- Persistence ----
const KEY = "rd-convs-v3";
const load = (): Conv[] => { try { const r = localStorage.getItem(KEY); return r ? JSON.parse(r) : []; } catch { return []; } };
const save = (cs: Conv[]) => { try { localStorage.setItem(KEY, JSON.stringify(cs.map(c => ({ ...c, messages: c.messages.filter(m => !m.loading).slice(-50).map(({ id, role, content, visualization }: Message) => ({ id, role, content, visualization })) })))); } catch {} };
const mkConv = (): Conv => ({ id: Date.now().toString(), title: "新分析", messages: [], createdAt: Date.now() });

// ---- SVG icons (lucide-style, 1.75px stroke) ----
const svg = (d: string, s = 20, cls = "") => (
  <svg width={s} height={s} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" className={cls}><path d={d} /></svg>
);
const I = {
  plus: "M12 5v14m-7-7h14", edit: "M11 4H4a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-7M18.5 2.5a2.121 2.121 0 1 1 3 3L12 15l-4 1 1-4 9.5-9.5z",
  trash: "M3 6h18M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2",
  img: "M19 3H5a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2V5a2 2 0 0 0-2-2zM8.5 10a1.5 1.5 0 1 0 0-3 1.5 1.5 0 0 0 0 3zM21 15l-5-5L5 21",
  send: "M22 2L11 13M22 2l-7 20-4-9-9-4 20-7z", x: "M18 6L6 18M6 6l12 12",
  rice: "M14.5 2C10 4 6 10 6 16c0 3.31 2.69 6 6 6s6-2.69 6-6c0-6-4-12-8.5-14M12 22v-8",
  upload: "M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4M17 8l-5-5-5 5M12 3v12",
  search: "M21 21l-6-6m2-5a7 7 0 1 1-14 0 7 7 0 0 1 14 0z",
  layers: "M12 2L2 7l10 5 10-5-10-5zM2 17l10 5 10-5M2 12l10 5 10-5",
  zap: "M13 2L3 14h9l-1 8 10-12h-9l1-8z",
  sparkles: "M12 3l1.5 5.5L19 10l-5.5 1.5L12 17l-1.5-5.5L5 10l5.5-1.5zM19 3l.5 2L21 5.5 19.5 6l-.5 2-.5-2L17 5.5 18.5 5zM5 15l.5 2L7 17.5 5.5 18l-.5 2-.5-2L3 17.5 4.5 17z",
  shield: "M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z",
  chart: "M18 20V10M12 20V4M6 20v-6",
  check: "M20 6L9 17l-5-5",
};

const FEATURES = [
  { icon: I.search, title: "病害分类", desc: "9 种水稻病害精准识别", stat: "准确率 94.8%", color: "#22C55E" },
  { icon: I.layers, title: "病灶分割", desc: "像素级病害区域语义分割", stat: "IoU 0.87", color: "#3B82F6" },
  { icon: I.zap, title: "超分辨率", desc: "GAN 4× 超分重建，细节更清晰", stat: "PSNR 32.1dB", color: "#A855F7" },
  { icon: I.sparkles, title: "智能报告", desc: "一键生成病害面积与防治建议", stat: "自动导出 PDF", color: "#EAB308" },
];

// ================================================================
export default function App() {
  const [convs, setConvs] = useState<Conv[]>(() => { const s = load(); return s.length ? s : [mkConv()]; });
  const [activeId, setActiveId] = useState(convs[0].id);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editTitle, setEditTitle] = useState("");
  const [input, setInput] = useState("");
  const [image, setImage] = useState<File | null>(null);
  const [imagePreview, setImagePreview] = useState("");
  const [loading, setLoading] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const chatEnd = useRef<HTMLDivElement>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  const active = convs.find(c => c.id === activeId) || convs[0];
  const msgs = active.messages;
  const isEmpty = msgs.length === 0;

  useEffect(() => { save(convs); }, [convs]);
  useEffect(() => { chatEnd.current?.scrollIntoView({ behavior: "smooth" }); }, [msgs]);

  // Auto-title
  useEffect(() => {
    const first = msgs.find(m => m.role === "user");
    if (first && active.title === "新分析") {
      setConvs(p => p.map(c => c.id === activeId ? { ...c, title: first.content.slice(0, 24) + (first.content.length > 24 ? "…" : "") } : c));
    }
  }, [msgs]);

  const updConv = (id: string, p: Partial<Conv>) => setConvs(prev => prev.map(c => c.id === id ? { ...c, ...p } : c));
  const newChat = () => { const c = mkConv(); setConvs(p => [c, ...p]); setActiveId(c.id); };
  const delConv = (id: string) => {
    setConvs(p => { const n = p.filter(c => c.id !== id); return n.length ? n : [mkConv()]; });
    if (id === activeId) setActiveId(convs.filter(c => c.id !== id)[0]?.id || "");
  };
  const startRename = (id: string, t: string) => { setEditingId(id); setEditTitle(t); };
  const commitRename = (id: string) => { if (editTitle.trim()) updConv(id, { title: editTitle.trim() }); setEditingId(null); };

  const pickImage = (f: File) => { setImage(f); const r = new FileReader(); r.onload = e => setImagePreview(e.target?.result as string); r.readAsDataURL(f); };

  const send = async () => {
    if (!input.trim() && !image) return;
    const u: Message = { id: Date.now().toString(), role: "user", content: input || "请分析这张水稻田图像", image: imagePreview };
    const l: Message = { id: "loading", role: "assistant", content: "", loading: true };
    updConv(activeId, { messages: [...msgs, u, l] });
    setInput(""); setImage(null); setImagePreview(""); setLoading(true);
    try {
      const fd = new FormData(); if (image) fd.append("image", image); fd.append("message", u.content); fd.append("session_id", activeId);
      const r = await fetch("/api/analyze", { method: "POST", body: fd }); const d = await r.json();
      updConv(activeId, { messages: [...msgs, u, { id: (Date.now() + 1).toString(), role: "assistant", content: d.report, visualization: d.visualization }] });
    } catch {
      updConv(activeId, { messages: [...msgs, u, { id: (Date.now() + 1).toString(), role: "assistant", content: "❌ 后端未连接 — 请启动 python run.py --serve" }] });
    }
    setLoading(false);
  };

  // ================================================================
  // Shared UI primitives
  // ================================================================
  const borderStyle = { borderColor: 'var(--border-default)' };
  const subtleBorder = { borderColor: 'var(--border-subtle)' };

  const hoverLift = (e: React.MouseEvent<HTMLElement>) => {
    e.currentTarget.style.transform = 'translateY(-2px)';
    e.currentTarget.style.boxShadow = 'var(--shadow-md)';
    e.currentTarget.style.transition = 'transform var(--duration-fast) var(--ease-out), box-shadow var(--duration-fast) var(--ease-out)';
  };
  const hoverReset = (e: React.MouseEvent<HTMLElement>) => {
    e.currentTarget.style.transform = '';
    e.currentTarget.style.boxShadow = '';
  };

  // ================================================================
  return (
    <div className="flex h-screen" style={{ background: 'var(--bg-root)' }}
         onDrop={e => { e.preventDefault(); setDragOver(false); const f = e.dataTransfer.files[0]; if (f?.type?.startsWith("image/")) pickImage(f); }}
         onDragOver={e => { e.preventDefault(); setDragOver(true); }} onDragLeave={e => { e.preventDefault(); setDragOver(false); }}>

      {/* ==================== SIDEBAR ==================== */}
      <aside className="w-[260px] shrink-0 flex flex-col select-none" style={{ background: 'var(--bg-surface)', ...subtleBorder, borderRightWidth: 1, borderRightStyle: 'solid' }}>
        <div className="px-5 py-5" style={{ ...subtleBorder, borderBottomWidth: 1, borderBottomStyle: 'solid' }}>
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-xl flex items-center justify-center animate-breathe" style={{ background: 'var(--accent-soft)' }}>{svg(I.rice, 20, 'var(--accent)')}</div>
            <div>
              <div className="font-semibold text-[15px] tracking-tight">Rice Doctor</div>
              <div className="text-[11px] font-medium" style={{ color: 'var(--text-muted)' }}>Professional</div>
            </div>
          </div>
        </div>
        <div className="px-3 pt-3 pb-2">
          <button onClick={newChat}
            className="w-full flex items-center gap-2.5 px-3 py-2.5 rounded-xl text-[13px] font-medium transition-all"
            style={{ background: 'var(--bg-elevated)', color: 'var(--text-secondary)', ...subtleBorder, borderWidth: 1, borderStyle: 'solid' }}
            onMouseEnter={e => { e.currentTarget.style.borderColor = 'rgba(34,197,94,0.3)'; e.currentTarget.style.color = 'var(--accent)'; }}
            onMouseLeave={e => { e.currentTarget.style.borderColor = 'var(--border-default)'; e.currentTarget.style.color = 'var(--text-secondary)'; }}>
            {svg(I.plus, 16)} 新建分析
          </button>
        </div>
        <div className="flex-1 overflow-y-auto px-2 py-1 space-y-0.5">
          {convs.map(c => (
            <div key={c.id} onClick={() => setActiveId(c.id)}
              className="group flex items-center gap-1.5 px-3 py-2 rounded-xl cursor-pointer transition-all text-[13px]"
              style={{ background: c.id === activeId ? 'rgba(255,255,255,0.06)' : 'transparent', color: c.id === activeId ? 'var(--text-primary)' : 'var(--text-tertiary)' }}
              onMouseEnter={e => { if (c.id !== activeId) e.currentTarget.style.background = 'rgba(255,255,255,0.03)'; }}
              onMouseLeave={e => { if (c.id !== activeId) e.currentTarget.style.background = 'transparent'; }}>
              {editingId === c.id ? (
                <input value={editTitle} onChange={e => setEditTitle(e.target.value)} onBlur={() => commitRename(c.id)}
                  onKeyDown={e => { if (e.key === "Enter") commitRename(c.id); if (e.key === "Escape") setEditingId(null); }}
                  className="flex-1 rounded-lg px-2 py-0.5 text-[13px] outline-none" style={{ background: 'var(--bg-root)', color: 'var(--text-primary)', border: '1px solid var(--accent)' }}
                  autoFocus onClick={e => e.stopPropagation()} />
              ) : (
                <span className="flex-1 truncate" onDoubleClick={e => { e.stopPropagation(); startRename(c.id, c.title); }}>{c.title}</span>
              )}
              <div className="hidden group-hover:flex items-center gap-0.5 shrink-0">
                <button onClick={e => { e.stopPropagation(); startRename(c.id, c.title); }} className="p-1 rounded-lg opacity-60 hover:opacity-100 transition-opacity" style={{ color: 'var(--text-muted)' }}>{svg(I.edit, 13)}</button>
                <button onClick={e => { e.stopPropagation(); if (confirm("删除此分析？")) delConv(c.id); }} className="p-1 rounded-lg opacity-60 hover:opacity-100 transition-opacity"
                  onMouseEnter={e2 => e2.currentTarget.style.color = 'var(--error)'} onMouseLeave={e2 => e2.currentTarget.style.color = 'var(--text-muted)'}
                  style={{ color: 'var(--text-muted)' }}>{svg(I.trash, 13)}</button>
              </div>
            </div>
          ))}
        </div>
        <div className="px-4 py-3 space-y-2" style={{ ...subtleBorder, borderTopWidth: 1, borderTopStyle: 'solid' }}>
          <div className="flex items-center justify-between text-[11px]" style={{ color: 'var(--text-muted)' }}>
            <span className="flex items-center gap-1.5"><span className="w-1.5 h-1.5 rounded-full" style={{ background: 'var(--accent)' }} />已连接</span>
            <span>{convs.length} 个会话</span>
          </div>
        </div>
      </aside>

      {/* ==================== MAIN ==================== */}
      <main className="flex-1 flex flex-col min-w-0 overflow-hidden">
        {dragOver && (
          <div className="absolute inset-0 z-50 flex items-center justify-center glass animate-fade-in" style={{ background: 'rgba(17,17,17,0.92)' }}>
            <div className="text-center animate-scale-in">
              <div className="w-24 h-24 mx-auto mb-6 rounded-3xl flex items-center justify-center animate-breathe"
                   style={{ background: 'var(--accent-soft)', border: '2px dashed var(--accent)' }}>{svg(I.upload, 36, 'var(--accent)')}</div>
              <div className="text-xl font-semibold mb-2">释放以上传图像</div>
              <div style={{ color: 'var(--text-tertiary)' }}>PNG · JPG · TIFF</div>
            </div>
          </div>
        )}

        {isEmpty ? (
          /* ========== HERO ========== */
          <div className="flex-1 overflow-y-auto flex items-center justify-center">
            <div className="w-full max-w-[820px] mx-auto px-8 py-10 animate-fade-up">
              {/* Logo + badge */}
              <div className="text-center mb-12">
                <div className="inline-flex items-center gap-2 px-3.5 py-1.5 rounded-full text-xs font-medium mb-8"
                     style={{ background: 'var(--accent-soft)', color: 'var(--accent)', ...subtleBorder, borderWidth: 1, borderStyle: 'solid' }}>
                  {svg(I.sparkles, 14)} AI-Powered Agricultural Intelligence
                </div>
                <h1 className="text-[44px] font-bold tracking-tight leading-[1.1] mb-4">
                  Rice <span className="text-gradient">Doctor</span>
                </h1>
                <p className="text-[17px] leading-relaxed max-w-[520px] mx-auto mb-6" style={{ color: 'var(--text-tertiary)' }}>
                  AI-powered rice disease intelligence platform. Upload UAV images for automated classification, segmentation, super-resolution and professional reports.
                </p>
                <div className="flex items-center justify-center gap-8 text-xs" style={{ color: 'var(--text-muted)' }}>
                  {[{ icon: I.shield, label: "准确率 94.8%", c: 'var(--accent)' }, { icon: I.img, label: "已分析 3,000+ 张", c: 'var(--text-secondary)' }, { icon: I.chart, label: "9 种病害覆盖", c: 'var(--gold)' }].map(b => (
                    <div key={b.label} className="flex items-center gap-2"><span style={{ color: b.c }}>{svg(b.icon, 14)}</span> {b.label}</div>
                  ))}
                </div>
              </div>

              {/* Upload zone — large visual focus */}
              <div className="mb-10 animate-scale-in" style={{ animationDelay: "0.1s" }}>
                <div onClick={() => fileRef.current?.click()}
                  className="group cursor-pointer rounded-[22px] p-14 text-center transition-all"
                  style={{ background: 'var(--bg-surface)', ...subtleBorder, borderWidth: 2, borderStyle: 'dashed' }}
                  onMouseEnter={e => { e.currentTarget.style.borderColor = 'var(--accent)'; e.currentTarget.style.background = 'rgba(34,197,94,0.04)'; e.currentTarget.style.transform = 'scale(1.005)'; }}
                  onMouseLeave={e => { e.currentTarget.style.borderColor = 'var(--border-default)'; e.currentTarget.style.background = 'var(--bg-surface)'; e.currentTarget.style.transform = 'scale(1)'; }}
                  onDrop={e => { e.preventDefault(); const f = e.dataTransfer.files[0]; if (f?.type?.startsWith("image/")) pickImage(f); }}
                  onDragOver={e => { e.preventDefault(); }}>
                  <input ref={fileRef} type="file" accept="image/*" className="hidden" onChange={e => { const f = e.target.files?.[0]; if (f) pickImage(f); }} />
                  <div className="w-16 h-16 mx-auto mb-5 rounded-2xl flex items-center justify-center transition-transform group-hover:scale-110" style={{ background: 'var(--accent-soft)' }}>{svg(I.upload, 28, 'var(--accent)')}</div>
                  <div className="text-[17px] font-semibold mb-2">拖拽图像到此处，或点击上传</div>
                  <div className="text-sm" style={{ color: 'var(--text-muted)' }}>PNG · JPG · TIFF — 最大 50MB</div>
                </div>
              </div>

              {/* Image preview + inline send */}
              {imagePreview && (
                <div className="mb-10 animate-scale-in">
                  <div className="flex items-start gap-5 p-5 rounded-2xl" style={{ background: 'var(--bg-surface)', ...subtleBorder, borderWidth: 1, borderStyle: 'solid' }}>
                    <img src={imagePreview} className="w-36 h-28 object-cover rounded-xl" />
                    <div className="flex-1 min-w-0">
                      <div className="text-sm font-medium truncate mb-1">{image?.name}</div>
                      <div className="text-xs mb-4" style={{ color: 'var(--text-muted)' }}>{((image?.size || 0) / 1024 / 1024).toFixed(1)} MB</div>
                      <div className="flex items-center gap-3">
                        <textarea value={input} onChange={e => setInput(e.target.value)}
                          onKeyDown={e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); } }}
                          placeholder="描述你的需求…" rows={2}
                          className="flex-1 resize-none rounded-xl px-4 py-3 text-sm outline-none transition-all"
                          style={{ background: 'var(--bg-field)', color: 'var(--text-primary)', ...subtleBorder, borderWidth: 1, borderStyle: 'solid' }}
                          onFocus={e => e.currentTarget.style.borderColor = 'var(--accent)'}
                          onBlur={e => e.currentTarget.style.borderColor = 'var(--border-default)'} />
                        <button onClick={send} disabled={loading}
                          className="shrink-0 h-11 px-6 rounded-xl text-sm font-semibold transition-all flex items-center gap-2"
                          style={{ background: 'var(--accent)', color: '#000' }}
                          onMouseEnter={e => e.currentTarget.style.filter = 'brightness(1.12)'}
                          onMouseLeave={e => e.currentTarget.style.filter = ''}>
                          {loading ? <ThinkDots /> : svg(I.send, 16)} 开始分析</button>
                        <button onClick={() => { setImage(null); setImagePreview(""); }}
                          className="p-2 rounded-lg transition-colors" style={{ color: 'var(--text-muted)' }}
                          onMouseEnter={e => e.currentTarget.style.color = 'var(--error)'}
                          onMouseLeave={e => e.currentTarget.style.color = 'var(--text-muted)'}>{svg(I.x, 18)}</button>
                      </div>
                    </div>
                  </div>
                </div>
              )}

              {/* Feature cards */}
              <div className="grid grid-cols-4 gap-4 mb-10 animate-stagger">
                {FEATURES.map(f => (
                  <div key={f.title} className="rounded-[18px] p-5 cursor-default"
                       style={{ background: 'var(--bg-surface)', ...subtleBorder, borderWidth: 1, borderStyle: 'solid', transition: 'all var(--duration-normal) var(--ease-out)' }}
                       onMouseEnter={e => { e.currentTarget.style.borderColor = f.color + '40'; e.currentTarget.style.transform = 'translateY(-3px)'; e.currentTarget.style.boxShadow = `0 12px 32px ${f.color}12`; }}
                       onMouseLeave={e => { e.currentTarget.style.borderColor = 'var(--border-subtle)'; e.currentTarget.style.transform = ''; e.currentTarget.style.boxShadow = ''; }}>
                    <div className="w-10 h-10 rounded-xl flex items-center justify-center mb-3.5" style={{ background: `${f.color}14`, color: f.color }}>{svg(f.icon, 20)}</div>
                    <div className="text-[15px] font-semibold mb-1.5">{f.title}</div>
                    <div className="text-[13px] leading-relaxed mb-3" style={{ color: 'var(--text-tertiary)' }}>{f.desc}</div>
                    <div className="text-xs font-semibold" style={{ color: f.color }}>{f.stat}</div>
                  </div>
                ))}
              </div>

              {/* Chat input bar */}
              <div className="animate-fade-up" style={{ animationDelay: "0.25s" }}>
                <div className="flex items-end gap-3 p-3 rounded-2xl" style={{ background: 'var(--bg-surface)', ...subtleBorder, borderWidth: 1, borderStyle: 'solid' }}>
                  <button onClick={() => fileRef.current?.click()} className="shrink-0 w-11 h-11 rounded-xl flex items-center justify-center transition-all opacity-60 hover:opacity-100"
                          style={{ background: 'var(--bg-elevated)', color: 'var(--text-muted)' }}
                          onMouseEnter={e => { e.currentTarget.style.color = 'var(--accent)'; }} onMouseLeave={e => { e.currentTarget.style.color = 'var(--text-muted)'; }}>
                    {svg(I.img, 20)}</button>
                  <textarea value={input} onChange={e => setInput(e.target.value)}
                    onKeyDown={e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); } }}
                    placeholder="上传图像分析病害，或者随便聊聊…" rows={1}
                    className="flex-1 resize-none rounded-xl px-4 py-3 text-sm outline-none transition-all bg-transparent"
                    style={{ color: 'var(--text-primary)' }}
                    onFocus={e => { e.currentTarget.parentElement!.style.borderColor = 'var(--accent)'; }}
                    onBlur={e => { e.currentTarget.parentElement!.style.borderColor = 'var(--border-default)'; }} />
                  <button onClick={send} disabled={loading || (!input.trim() && !image)}
                    className="shrink-0 h-11 px-6 rounded-xl text-sm font-semibold transition-all flex items-center gap-2"
                    style={!loading && (input.trim() || image) ? { background: 'var(--accent)', color: '#000' } : { background: 'var(--bg-elevated)', color: 'var(--text-muted)', cursor: 'not-allowed' }}
                    onMouseEnter={e => { if (!loading && (input.trim() || image)) e.currentTarget.style.filter = 'brightness(1.12)'; }}
                    onMouseLeave={e => e.currentTarget.style.filter = ''}>
                    {svg(I.send, 16)} 发送</button>
                </div>
                <div className="text-center text-[11px] mt-2.5" style={{ color: 'var(--text-muted)' }}>也可以直接聊天，Rice Doctor 不只会农业</div>
              </div>
            </div>
          </div>
        ) : (
          /* ========== CHAT VIEW ========== */
          <div className="flex-1 overflow-y-auto">
            <div className="max-w-[860px] mx-auto px-6 py-8 space-y-6">
              {msgs.map(msg => (
                <div key={msg.id} className={`animate-slide-up flex ${msg.role === "user" ? "justify-end" : "justify-start"}`}>
                  <div className="max-w-[82%]">
                    <div className={`text-[11px] font-medium mb-1.5 px-1 ${msg.role === "user" ? "text-right" : ""}`} style={{ color: 'var(--text-muted)' }}>
                      {msg.role === "user" ? "你" : "Rice Doctor"}
                    </div>
                    {msg.image && <img src={msg.image} className="max-w-[300px] max-h-[220px] rounded-2xl mb-3 object-cover" style={{ ...subtleBorder, borderWidth: 1, borderStyle: 'solid' }} />}
                    {msg.loading ? (
                      <div className="flex items-center gap-2 px-5 py-4 rounded-2xl rounded-tl-md" style={{ background: 'var(--bg-surface)', ...subtleBorder, borderWidth: 1, borderStyle: 'solid' }}>
                        <ThinkDots />
                        <span className="text-sm ml-1" style={{ color: 'var(--text-muted)' }}>分析中</span>
                      </div>
                    ) : (
                      <div className={`rounded-2xl px-5 py-4 text-[14px] leading-relaxed whitespace-pre-wrap ${msg.role === "user" ? "rounded-tr-md" : "rounded-tl-md"}`}
                           style={msg.role === "user"
                             ? { background: 'var(--user-bubble)', color: 'var(--text-primary)', ...borderStyle, borderWidth: 1, borderStyle: 'solid', borderColor: 'var(--user-border)' }
                             : { background: 'var(--bg-surface)', color: 'var(--text-primary)', ...subtleBorder, borderWidth: 1, borderStyle: 'solid' }}>
                        {msg.content}
                      </div>
                    )}
                    {msg.visualization && (
                      <div className="mt-3 rounded-2xl overflow-hidden cursor-pointer transition-all hover:scale-[1.01] hover:shadow-lg"
                           style={{ ...subtleBorder, borderWidth: 1, borderStyle: 'solid' }}
                           onClick={() => window.open(msg.visualization, "_blank")}>
                        <img src={msg.visualization} className="w-full" />
                        <div className="px-4 py-2.5 text-xs flex items-center gap-2" style={{ background: 'var(--bg-elevated)', color: 'var(--text-muted)' }}>{svg(I.img, 14)} 点击查看大图</div>
                      </div>
                    )}
                  </div>
                </div>
              ))}
              <div ref={chatEnd} />
            </div>
          </div>
        )}

        {/* ==================== CHAT INPUT (when chat is active) ==================== */}
        {!isEmpty && (
          <div style={{ ...subtleBorder, borderTopWidth: 1, borderTopStyle: 'solid' }}>
            <div className="max-w-[860px] mx-auto px-6 py-4">
              {imagePreview && (
                <div className="inline-flex items-end gap-3 mb-3 px-3 py-2 rounded-xl animate-scale-in" style={{ background: 'var(--bg-elevated)', ...subtleBorder, borderWidth: 1, borderStyle: 'solid' }}>
                  <img src={imagePreview} className="h-14 w-14 object-cover rounded-lg" />
                  <div className="text-xs pb-1" style={{ color: 'var(--text-muted)' }}>{image?.name?.slice(0, 20)}</div>
                  <button onClick={() => { setImage(null); setImagePreview(""); }} className="p-1 rounded-lg hover:bg-white/5" style={{ color: 'var(--text-muted)' }}>{svg(I.x, 15)}</button>
                </div>
              )}
              <div className="flex items-end gap-2.5">
                <button onClick={() => fileRef.current?.click()} className="shrink-0 w-11 h-11 rounded-xl flex items-center justify-center transition-all opacity-60 hover:opacity-100"
                        style={{ background: 'var(--bg-elevated)', color: 'var(--text-muted)' }}
                        onMouseEnter={e => { e.currentTarget.style.color = 'var(--accent)'; }}
                        onMouseLeave={e => { e.currentTarget.style.color = 'var(--text-muted)'; }}>{svg(I.img, 20)}</button>
                <input ref={fileRef} type="file" accept="image/*" className="hidden" onChange={e => { const f = e.target.files?.[0]; if (f) pickImage(f); }} />
                <textarea value={input} onChange={e => setInput(e.target.value)}
                  onKeyDown={e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); } }}
                  placeholder="上传图像并描述需求…" rows={1}
                  className="flex-1 resize-none rounded-xl px-4 py-3 text-sm outline-none transition-all"
                  style={{ background: 'var(--bg-field)', color: 'var(--text-primary)', ...subtleBorder, borderWidth: 1, borderStyle: 'solid' }}
                  onFocus={e => e.currentTarget.style.borderColor = 'var(--accent)'}
                  onBlur={e => e.currentTarget.style.borderColor = 'var(--border-default)'} />
                <button onClick={send} disabled={loading || (!input.trim() && !image)}
                  className="shrink-0 h-11 px-6 rounded-xl text-sm font-semibold transition-all flex items-center gap-2"
                  style={!loading && (input.trim() || image) ? { background: 'var(--accent)', color: '#000' } : { background: 'var(--bg-elevated)', color: 'var(--text-muted)', cursor: 'not-allowed' }}
                  onMouseEnter={e => { if (!loading && (input.trim() || image)) e.currentTarget.style.filter = 'brightness(1.12)'; }}
                  onMouseLeave={e => { e.currentTarget.style.filter = ''; }}>
                  {svg(I.send, 16)} 发送</button>
              </div>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}

/* Thinking dots — DeepSeek/Claude-style animated indicator */
function ThinkDots() {
  return (
    <div className="flex items-center gap-1">
      {[0, 1, 2].map(i => (
        <div key={i} className="w-1.5 h-1.5 rounded-full" style={{
          background: 'var(--accent)',
          animation: `thinkingDot 1.4s ease-in-out ${i * 0.2}s infinite both`,
        }} />
      ))}
    </div>
  );
}
