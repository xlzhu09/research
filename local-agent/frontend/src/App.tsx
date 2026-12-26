import React, { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  Bot,
  Check,
  ChevronDown,
  ChevronRight,
  Cpu,
  FolderOpen,
  Globe,
  Plus,
  Send,
  ShieldAlert,
  Square,
  Terminal,
  User,
  Wrench,
  X,
} from "lucide-react";
import { fetchGpuStats, fetchHealth, sendApproval, streamAgentChat } from "./api";
import { ChatMessage, GpuStats, HealthStatus, ModelConfig, ThinkingEffort, ToolEvent } from "./types";

const STARTER_PROMPTS = [
  "List the files in this workspace and summarize the project structure.",
  "Search the web for the latest PyTorch Blackwell FP4 support and summarize in 3 bullets.",
  "Inspect local-llm-inference/infer.py and suggest 2 improvements.",
  "Help me plan a 4-day Tokyo itinerary focused on food and coffee.",
];

const DEFAULT_CONFIG: ModelConfig = {
  api_base_url: "http://127.0.0.1:8001/v1",
  api_model: "AxionML/Qwen3.5-4B-NVFP4",
  api_key: "",
  enable_thinking: true,
  thinking_effort: "medium",
  temperature: 0.4,
  max_new_tokens: 2048,
};

function summarizeToolArgs(name: string, args: Record<string, unknown>): string {
  if (name === "web_search") return String(args.query ?? "");
  if (name === "fetch_url") return String(args.url ?? "");
  if (name === "read_file" || name === "write_file" || name === "edit_file" || name === "list_files") {
    return String(args.path ?? ".");
  }
  if (name === "search_files") return String(args.query ?? "");
  if (name === "run_shell") return String(args.command ?? "");
  return "";
}

function ToolCard({
  tool,
  onApprove,
}: {
  tool: ToolEvent;
  onApprove: (approvalId: string, approved: boolean) => void;
}) {
  const [open, setOpen] = useState(Boolean(tool.pendingApprovalId));

  useEffect(() => {
    if (tool.pendingApprovalId) setOpen(true);
  }, [tool.pendingApprovalId]);

  const argPreview = summarizeToolArgs(tool.name, tool.arguments);

  return (
    <div className={`tool-card ${tool.pendingApprovalId ? "tool-card-pending" : ""}`}>
      <button className="tool-header" onClick={() => setOpen((o) => !o)} type="button">
        <span className="tool-header-left">
          {open ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
          <Wrench size={13} />
          <span className="tool-name">{tool.name}</span>
          {argPreview && <span className="tool-preview truncate">{argPreview}</span>}
        </span>
        <span className="tool-status">
          {tool.pendingApprovalId ? (
            <span className="badge badge-warn">Needs Approval</span>
          ) : tool.output !== undefined ? (
            tool.approved === false ? (
              <span className="badge badge-err">Rejected</span>
            ) : (
              <span className="badge badge-ok">
                Done{tool.elapsed_s !== undefined ? ` · ${tool.elapsed_s}s` : ""}
              </span>
            )
          ) : (
            <span className="badge badge-run">Running…</span>
          )}
        </span>
      </button>

      {open && (
        <div className="tool-body">
          <div className="tool-section-label">Arguments</div>
          <pre className="tool-pre">{JSON.stringify(tool.arguments, null, 2)}</pre>

          {tool.pendingApprovalId && (
            <div className="approval-bar">
              <div className="approval-text">
                <ShieldAlert size={15} />
                <span>
                  Allow agent to run <strong>{tool.name}</strong>?
                </span>
              </div>
              <div className="approval-actions">
                <button
                  type="button"
                  className="btn btn-approve"
                  onClick={() => onApprove(tool.pendingApprovalId!, true)}
                >
                  <Check size={14} /> Approve
                </button>
                <button
                  type="button"
                  className="btn btn-reject"
                  onClick={() => onApprove(tool.pendingApprovalId!, false)}
                >
                  <X size={14} /> Reject
                </button>
              </div>
            </div>
          )}

          {tool.output !== undefined && (
            <>
              <div className="tool-section-label">Output</div>
              <pre className="tool-pre tool-output">{tool.output}</pre>
            </>
          )}
        </div>
      )}
    </div>
  );
}

export default function App() {
  const [config, setConfig] = useState<ModelConfig>(DEFAULT_CONFIG);
  const [workspace, setWorkspace] = useState<string>("");
  const [enabledTools, setEnabledTools] = useState<Record<string, boolean>>({
    files: true,
    shell: true,
    web: true,
  });
  const [requireApproval, setRequireApproval] = useState<boolean>(true);
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [gpu, setGpu] = useState<GpuStats | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState<string>("");
  const [isStreaming, setIsStreaming] = useState<boolean>(false);

  const abortRef = useRef<AbortController | null>(null);
  const bottomRef = useRef<HTMLDivElement | null>(null);

  const refreshHealth = async () => {
    try {
      const h = await fetchHealth();
      setHealth(h);
      setWorkspace((prev) => prev || h.default_workspace);
    } catch {
      setHealth(null);
    }
  };

  useEffect(() => {
    refreshHealth();
  }, []);

  useEffect(() => {
    let active = true;
    const pollGpu = async () => {
      if (document.hidden) return;
      try {
        const res = await fetchGpuStats();
        if (!active) return;
        setGpu(res.gpu);
      } catch {
        // Ignore transient poll errors
      }
    };
    pollGpu();
    const timer = window.setInterval(pollGpu, 2000);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const handleApprove = async (approvalId: string, approved: boolean) => {
    setMessages((prev) =>
      prev.map((m) =>
        m.tools
          ? {
              ...m,
              tools: m.tools.map((t) =>
                t.pendingApprovalId === approvalId ? { ...t, pendingApprovalId: undefined } : t
              ),
            }
          : m
      )
    );
    try {
      await sendApproval(approvalId, approved);
    } catch (err) {
      console.error(err);
    }
  };

  const sendMessage = async (text?: string) => {
    const prompt = (text ?? input).trim();
    if (!prompt || isStreaming) return;

    const userMsg: ChatMessage = { id: crypto.randomUUID(), role: "user", content: prompt };
    const assistantId = crypto.randomUUID();
    const assistantMsg: ChatMessage = { id: assistantId, role: "assistant", content: "", tools: [] };

    const nextHistory = [
      ...messages.map((m) => ({ role: m.role, content: m.content })),
      { role: "user", content: prompt },
    ];

    setMessages((prev) => [...prev, userMsg, assistantMsg]);
    setInput("");
    setIsStreaming(true);

    const controller = new AbortController();
    abortRef.current = controller;

    const activeGroups = Object.entries(enabledTools)
      .filter(([, on]) => on)
      .map(([k]) => k);

    try {
      await streamAgentChat(
        {
          messages: nextHistory,
          config,
          workspace,
          enabled_tools: activeGroups,
          require_approval: requireApproval,
        },
        (evt) => {
          setMessages((prev) =>
            prev.map((m) => {
              if (m.id !== assistantId) return m;
              if (evt.type === "status") {
                return { ...m, status: evt.message };
              }
              if (evt.type === "token") {
                return { ...m, content: m.content + evt.content };
              }
              if (evt.type === "step_text") {
                return { ...m, content: evt.content };
              }
              if (evt.type === "tool_call") {
                const existing = m.tools ?? [];
                return {
                  ...m,
                  tools: [...existing, { id: evt.id, name: evt.name, arguments: evt.arguments }],
                };
              }
              if (evt.type === "approval_required") {
                return {
                  ...m,
                  tools: (m.tools ?? []).map((t) =>
                    t.id === evt.tool_call_id ? { ...t, pendingApprovalId: evt.approval_id } : t
                  ),
                };
              }
              if (evt.type === "tool_result") {
                return {
                  ...m,
                  tools: (m.tools ?? []).map((t) =>
                    t.id === evt.id
                      ? {
                          ...t,
                          output: evt.output,
                          approved: evt.approved,
                          elapsed_s: evt.elapsed_s,
                          pendingApprovalId: undefined,
                        }
                      : t
                  ),
                };
              }
              if (evt.type === "done") {
                return {
                  ...m,
                  status: "",
                  content: evt.content || m.content,
                  elapsed_s: evt.usage?.elapsed_s,
                };
              }
              if (evt.type === "error") {
                return { ...m, status: "", error: evt.message };
              }
              return m;
            })
          );
        },
        controller.signal
      );
    } catch (err) {
      if ((err as Error).name !== "AbortError") {
        setMessages((prev) =>
          prev.map((m) => (m.id === assistantId ? { ...m, status: "", error: (err as Error).message } : m))
        );
      }
    } finally {
      setIsStreaming(false);
      abortRef.current = null;
      refreshHealth();
    }
  };

  const stopStreaming = () => {
    abortRef.current?.abort();
  };

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="sidebar-brand">
          <Bot size={20} />
          <span>Local Agent</span>
          <button
            type="button"
            className="btn-icon"
            title="New Chat"
            onClick={() => setMessages([])}
            disabled={isStreaming}
          >
            <Plus size={16} />
          </button>
        </div>

        <div className="sidebar-section">
          <label className="field-label">Model Server (OpenAI-Compatible)</label>
          <input
            className="input"
            value={config.api_base_url}
            onChange={(e) => setConfig((c) => ({ ...c, api_base_url: e.target.value }))}
            placeholder="http://127.0.0.1:8001/v1"
          />

          <label className="field-label">Model Name</label>
          <input
            className="input"
            value={config.api_model}
            onChange={(e) => setConfig((c) => ({ ...c, api_model: e.target.value }))}
            placeholder="AxionML/Qwen3.5-4B-NVFP4"
          />

          <div className="row-2">
            <div>
              <label className="field-label">API Key (optional)</label>
              <input
                className="input"
                type="password"
                value={config.api_key}
                onChange={(e) => setConfig((c) => ({ ...c, api_key: e.target.value }))}
                placeholder="Not needed for local vLLM"
              />
            </div>
            <div>
              <label className="field-label">Temp</label>
              <input
                className="input"
                type="number"
                step="0.1"
                min="0"
                max="1.5"
                value={config.temperature}
                onChange={(e) =>
                  setConfig((c) => ({ ...c, temperature: parseFloat(e.target.value) || 0 }))
                }
              />
            </div>
          </div>

          <label className="checkbox-row">
            <input
              type="checkbox"
              checked={config.enable_thinking}
              onChange={(e) => setConfig((c) => ({ ...c, enable_thinking: e.target.checked }))}
            />
            <span>Enable thinking mode</span>
          </label>

          {config.enable_thinking && (
            <div className="effort-block">
              <label className="field-label">Thinking Effort</label>
              <div className="segmented segmented-3">
                {(["low", "medium", "high"] as ThinkingEffort[]).map((level) => (
                  <button
                    key={level}
                    type="button"
                    className={config.thinking_effort === level ? "active" : ""}
                    onClick={() => setConfig((c) => ({ ...c, thinking_effort: level }))}
                  >
                    {level.charAt(0).toUpperCase() + level.slice(1)}
                  </button>
                ))}
              </div>
            </div>
          )}

          {gpu?.available && (
            <div className="gpu-box">
              <div className="gpu-row">
                <Cpu size={14} />
                <span className="truncate">{gpu.name}</span>
                <span className="gpu-live-badge">LIVE</span>
              </div>

              <div className="meter-block">
                <div className="meter-label">
                  <span>GPU Util</span>
                  <span>{gpu.utilization_pct}%</span>
                </div>
                <div className="meter-track">
                  <div
                    className="meter-fill meter-util"
                    style={{ width: `${Math.min(100, gpu.utilization_pct ?? 0)}%` }}
                  />
                </div>
              </div>

              <div className="meter-block">
                <div className="meter-label">
                  <span>VRAM</span>
                  <span>
                    {gpu.memory_used_gb} / {gpu.memory_total_gb} GB ({gpu.memory_pct}%)
                  </span>
                </div>
                <div className="meter-track">
                  <div
                    className={`meter-fill ${
                      (gpu.memory_pct ?? 0) >= 90
                        ? "meter-err"
                        : (gpu.memory_pct ?? 0) >= 75
                        ? "meter-warn"
                        : "meter-vram"
                    }`}
                    style={{ width: `${Math.min(100, gpu.memory_pct ?? 0)}%` }}
                  />
                </div>
              </div>

              <div className="gpu-pills">
                {gpu.temperature_c != null && <span>{gpu.temperature_c}°C</span>}
                {gpu.power_w != null && (
                  <span>
                    {gpu.power_w}W{gpu.power_limit_w ? ` / ${gpu.power_limit_w}W` : ""}
                  </span>
                )}
              </div>
            </div>
          )}
        </div>

        <div className="sidebar-section">
          <label className="field-label">
            <FolderOpen size={13} /> Workspace Root
          </label>
          <input
            className="input"
            value={workspace}
            onChange={(e) => setWorkspace(e.target.value)}
            placeholder="Path to project folder"
          />
        </div>

        <div className="sidebar-section">
          <label className="field-label">Agent Tools</label>
          <label className="checkbox-row">
            <input
              type="checkbox"
              checked={enabledTools.files}
              onChange={(e) => setEnabledTools((t) => ({ ...t, files: e.target.checked }))}
            />
            <FolderOpen size={13} />
            <span>Workspace files</span>
          </label>
          <label className="checkbox-row">
            <input
              type="checkbox"
              checked={enabledTools.shell}
              onChange={(e) => setEnabledTools((t) => ({ ...t, shell: e.target.checked }))}
            />
            <Terminal size={13} />
            <span>Shell execution</span>
          </label>
          <label className="checkbox-row">
            <input
              type="checkbox"
              checked={enabledTools.web}
              onChange={(e) => setEnabledTools((t) => ({ ...t, web: e.target.checked }))}
            />
            <Globe size={13} />
            <span>Web search & fetch</span>
          </label>
          <label className="checkbox-row">
            <input
              type="checkbox"
              checked={requireApproval}
              onChange={(e) => setRequireApproval(e.target.checked)}
            />
            <ShieldAlert size={13} />
            <span>Require approval (shell/edits)</span>
          </label>
        </div>
      </aside>

      <main className="chat-main">
        <header className="chat-header">
          <div className="chat-header-model">
            {config.api_model} <span className="tool-preview">@ {config.api_base_url}</span>
          </div>
          <div className={`status-dot ${health?.ok ? "online" : "offline"}`}>
            {health?.ok ? "Backend Ready" : "Backend Offline"}
          </div>
        </header>

        <div className="chat-messages">
          {messages.length === 0 ? (
            <div className="empty-state">
              <Bot size={36} className="empty-icon" />
              <h2>Local Agent</h2>
              <p>
                Code, inspect files, run approved commands, or research day-to-day topics powered by
                local vLLM (or any OpenAI-compatible engine).
              </p>
              <div className="starter-grid">
                {STARTER_PROMPTS.map((p) => (
                  <button
                    key={p}
                    type="button"
                    className="starter-card"
                    onClick={() => sendMessage(p)}
                  >
                    {p}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            messages.map((msg) => (
              <div key={msg.id} className={`msg msg-${msg.role}`}>
                <div className="msg-avatar">
                  {msg.role === "user" ? <User size={16} /> : <Bot size={16} />}
                </div>
                <div className="msg-body">
                  {msg.status && (
                    <div className="live-status">
                      <span className="pulse-dot" />
                      <span>{msg.status}</span>
                    </div>
                  )}
                  {msg.tools && msg.tools.length > 0 && (
                    <div className="tool-list">
                      {msg.tools.map((t) => (
                        <ToolCard key={t.id} tool={t} onApprove={handleApprove} />
                      ))}
                    </div>
                  )}
                  {msg.content && (
                    <div className="markdown-body">
                      <ReactMarkdown remarkPlugins={[remarkGfm]}>{msg.content}</ReactMarkdown>
                    </div>
                  )}
                  {msg.error && <div className="msg-error">Error: {msg.error}</div>}
                  {msg.elapsed_s !== undefined && (
                    <div className="msg-meta">{msg.elapsed_s}s</div>
                  )}
                </div>
              </div>
            ))
          )}
          <div ref={bottomRef} />
        </div>

        <form
          className="chat-composer"
          onSubmit={(e) => {
            e.preventDefault();
            sendMessage();
          }}
        >
          <textarea
            className="composer-input"
            rows={2}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                sendMessage();
              }
            }}
            placeholder="Ask anything — inspect code, edit files, run commands, or search the web… (Enter to send)"
            disabled={isStreaming}
          />
          {isStreaming ? (
            <button type="button" className="btn btn-stop" onClick={stopStreaming}>
              <Square size={15} /> Stop
            </button>
          ) : (
            <button type="submit" className="btn btn-send" disabled={!input.trim()}>
              <Send size={15} /> Send
            </button>
          )}
        </form>
      </main>
    </div>
  );
}
