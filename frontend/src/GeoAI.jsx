import React, { useEffect, useMemo, useRef, useState } from "react";

const API_ROOT = "/api/geoai";

export default function GeoAI({ viewerContext = {} }) {
  const [open, setOpen] = useState(false);
  const [message, setMessage] = useState("");
  const [messages, setMessages] = useState([]);
  const [history, setHistory] = useState([]);
  const [model, setModel] = useState("qwen3-vl:32b-instruct");
  const [health, setHealth] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const scrollRef = useRef(null);

  const contextText = useMemo(() => {
    const compact = {
      active_raster: viewerContext.activeRaster || null,
      container: viewerContext.container || null,
      raster_metadata: viewerContext.rasterInfo || null,
      selected_roi_statistics: viewerContext.roiAnalysis || null,
      selected_pixel_sample: viewerContext.pixelSample || null,
      selected_band: viewerContext.selectedBand || null,
      view_mode: viewerContext.viewMode || null,
    };
    try { return JSON.stringify(compact, null, 2).slice(0, 20000); }
    catch { return "Current viewer context is unavailable."; }
  }, [viewerContext]);

  const checkHealth = async () => {
    try {
      const response = await fetch(`${API_ROOT}/health`);
      const data = await response.json();
      setHealth(data);
      if (data.model) setModel(data.model);
    } catch {
      setHealth({ ollama_reachable: false, ollama_error: "GeoAI backend is not responding." });
    }
  };

  useEffect(() => {
    let alive = true;
    Promise.all([fetch(`${API_ROOT}/config`), fetch(`${API_ROOT}/health`)])
      .then(async ([configResponse, healthResponse]) => {
        const [config, nextHealth] = await Promise.all([configResponse.json(), healthResponse.json()]);
        if (!alive) return;
        if (config.model) setModel(config.model);
        setHealth(nextHealth);
      })
      .catch(() => { if (alive) setHealth({ ollama_reachable: false, ollama_error: "GeoAI backend is not responding." }); });
    return () => { alive = false; };
  }, []);

  useEffect(() => {
    if (scrollRef.current) scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
  }, [messages, busy]);

  const send = async (event) => {
    event?.preventDefault();
    const prompt = message.trim();
    if (!prompt || busy) return;
    const displayPrompt = prompt;
    setMessages(current => [...current, { role: "user", content: displayPrompt }, { role: "assistant", content: "GeoAI is thinking…", pending: true }]);
    setMessage(""); setError(""); setBusy(true);
    try {
      const response = await fetch(`${API_ROOT}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: prompt, history, context: contextText }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || `GeoAI request failed (${response.status}).`);
      setMessages(current => current.map((item, index) => index === current.length - 1
        ? { role: "assistant", content: data.answer, meta: `${data.provider} · ${data.model}` }
        : item));
      setHistory(current => [...current, { role: "user", content: displayPrompt }, { role: "assistant", content: data.answer }].slice(-40));
    } catch (sendError) {
      setMessages(current => current.map((item, index) => index === current.length - 1
        ? { role: "assistant", content: sendError.message, isError: true }
        : item));
      setError(sendError.message);
    } finally {
      setBusy(false);
      checkHealth();
    }
  };

  const clearChat = () => { setMessages([]); setHistory([]); setError(""); };
  const connected = Boolean(health?.ollama_reachable);

  return <>
    <button type="button" onClick={() => setOpen(value => !value)} aria-label="Open GeoAI assistant" style={styles.launcher}>
      <span style={styles.launcherMark}>✦</span><span>GeoAI</span><span style={{ ...styles.statusDot, background: connected ? "#34d399" : "#f59e0b" }} />
    </button>
    {open && <section style={styles.panel} aria-label="GeoAI assistant">
      <header style={styles.header}>
        <div><div style={styles.brand}><span style={styles.brandMark}>✦</span> GeoAI</div><div style={styles.subtitle}>Offline assistant · Ollama</div></div>
        <div style={styles.headerActions}><button type="button" title="New chat" onClick={clearChat} style={styles.headerButton}>＋</button><button type="button" title="Close" onClick={() => setOpen(false)} style={styles.headerButton}>×</button></div>
      </header>
      <div style={styles.connection}><span style={{ ...styles.statusDot, background: connected ? "#34d399" : "#f59e0b" }} />{connected ? `Ollama connected · ${model}` : "Waiting for Ollama service"}<button type="button" onClick={checkHealth} style={styles.refresh}>Refresh</button></div>
      <div ref={scrollRef} style={styles.messages}>
        {messages.length === 0 && <div style={styles.welcome}><div style={styles.welcomeIcon}>✦</div><h3 style={styles.welcomeTitle}>Ask GeoAI about your raster</h3><p style={styles.welcomeText}>GeoAI uses your local Ollama model to explain raster metadata and interpret statistics calculated by GeoTIFF Studio. It does not upload or attach files.</p><div style={styles.suggestions}>{["Explain the metadata of the active raster.", "Help me interpret the selected ROI statistics.", "What can I infer from the band values?"].map(prompt => <button type="button" key={prompt} onClick={() => setMessage(prompt)} style={styles.suggestion}>{prompt}</button>)}</div></div>}
        {messages.map((item, index) => <article key={index} style={{ ...styles.message, alignSelf: item.role === "user" ? "flex-end" : "stretch", background: item.role === "user" ? "#153a36" : "#151d27", borderColor: item.isError ? "#8f3b43" : "#293746" }}><div style={styles.messageRole}>{item.role === "user" ? "YOU" : "GEOAI"}</div><div style={{ ...styles.messageText, color: item.isError ? "#fca5a5" : "#e4edf5" }}>{item.content}</div>{item.meta && <div style={styles.meta}>{item.meta}</div>}</article>)}
      </div>
      <div style={styles.composer}>
        {error && <div style={styles.error}>{error}</div>}
        <form onSubmit={send}>
          <textarea value={message} onChange={event => setMessage(event.target.value)} onKeyDown={event => { if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); send(event); } }} placeholder="Ask GeoAI about your imagery…" rows={3} style={styles.input} />
          <div style={styles.controls}><span style={styles.modelLabel}>{model || "Ollama model"}</span><button type="submit" disabled={busy || !message.trim()} style={{ ...styles.sendButton, opacity: busy || !message.trim() ? 0.5 : 1 }}>{busy ? "Thinking…" : "Send ↑"}</button></div>
        </form>
        <div style={styles.disclaimer}>Ollama local chat · Sends viewer metadata and computed statistics only, not the full GeoTIFF.</div>
      </div>
    </section>}
  </>;
}

const styles = {
  launcher: { position: "fixed", right: 22, bottom: 22, zIndex: 3000, display: "flex", alignItems: "center", gap: 8, padding: "11px 16px", border: "1px solid #3b9889", borderRadius: 999, background: "#155e55", color: "#f0fdfa", fontWeight: 750, fontSize: 13, cursor: "pointer", boxShadow: "0 8px 28px #0008" },
  launcherMark: { fontSize: 18 }, statusDot: { width: 8, height: 8, borderRadius: 20, display: "inline-block", flex: "0 0 auto" },
  panel: { position: "fixed", right: 22, bottom: 78, zIndex: 3000, width: "min(440px, calc(100vw - 28px))", height: "min(690px, calc(100vh - 110px))", display: "flex", flexDirection: "column", overflow: "hidden", border: "1px solid #344656", borderRadius: 14, background: "#0d141c", color: "#e2e8f0", boxShadow: "0 18px 60px #000b", fontFamily: "Inter, sans-serif" },
  header: { padding: "14px 16px", display: "flex", alignItems: "center", justifyContent: "space-between", borderBottom: "1px solid #293746", background: "#111c26" }, brand: { fontWeight: 800, fontSize: 16, letterSpacing: ".02em" }, brandMark: { color: "#5eead4", marginRight: 7 }, subtitle: { marginTop: 3, color: "#8295a8", fontSize: 10 }, headerActions: { display: "flex", gap: 7 }, headerButton: { width: 29, height: 29, borderRadius: 6, border: "1px solid #354656", background: "#1a2733", color: "#dbe7ef", fontSize: 18, cursor: "pointer" },
  connection: { padding: "8px 14px", display: "flex", alignItems: "center", gap: 7, color: "#a8bac9", fontSize: 10, borderBottom: "1px solid #202d39" }, refresh: { marginLeft: "auto", border: 0, background: "transparent", color: "#69cbbb", cursor: "pointer", fontSize: 10 },
  messages: { flex: 1, minHeight: 0, overflowY: "auto", display: "flex", flexDirection: "column", gap: 10, padding: 13 }, welcome: { margin: "auto 0", textAlign: "center", padding: "18px 8px" }, welcomeIcon: { width: 42, height: 42, margin: "0 auto 10px", display: "grid", placeItems: "center", borderRadius: 12, background: "#153c37", color: "#5eead4", fontSize: 23 }, welcomeTitle: { margin: "0 0 7px", color: "#eff6ff", fontSize: 15 }, welcomeText: { maxWidth: 330, margin: "0 auto 16px", color: "#93a6b8", fontSize: 11, lineHeight: 1.6 }, suggestions: { display: "grid", gap: 7 }, suggestion: { padding: "9px 10px", border: "1px solid #2c414d", borderRadius: 8, background: "#121e28", color: "#b8c9d7", textAlign: "left", fontSize: 10, cursor: "pointer" },
  message: { maxWidth: "94%", padding: "10px 11px", border: "1px solid #293746", borderRadius: 10, whiteSpace: "pre-wrap", overflowWrap: "anywhere" }, messageRole: { marginBottom: 5, color: "#69cbbb", fontSize: 9, fontWeight: 800, letterSpacing: ".08em" }, messageText: { fontSize: 11, lineHeight: 1.6 }, meta: { marginTop: 7, paddingTop: 6, borderTop: "1px solid #34414d", color: "#8197a9", fontSize: 9 },
  composer: { padding: 10, borderTop: "1px solid #293746", background: "#111a23" }, error: { marginBottom: 6, color: "#fca5a5", fontSize: 10 }, input: { width: "100%", resize: "vertical", minHeight: 65, maxHeight: 140, padding: 10, border: "1px solid #344657", borderRadius: 8, outline: "none", background: "#0b1219", color: "#e2e8f0", font: "inherit", fontSize: 11, lineHeight: 1.5 }, controls: { display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6, marginTop: 7 }, modelLabel: { color: "#8da3b5", fontSize: 9, overflowWrap: "anywhere" }, sendButton: { padding: "7px 12px", border: "1px solid #368e81", borderRadius: 6, background: "#17675c", color: "white", fontSize: 10, fontWeight: 700, cursor: "pointer" }, disclaimer: { marginTop: 7, color: "#738697", fontSize: 8, lineHeight: 1.4, textAlign: "center" }
};
