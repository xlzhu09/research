import { GpuResponse, HealthStatus, ModelConfig, StreamEvent } from "./types";

export async function fetchHealth(): Promise<HealthStatus> {
  const res = await fetch("/api/health");
  if (!res.ok) throw new Error(`Health check failed: ${res.status}`);
  return res.json();
}

export async function fetchGpuStats(): Promise<GpuResponse> {
  const res = await fetch("/api/gpu");
  if (!res.ok) throw new Error(`GPU stats failed: ${res.status}`);
  return res.json();
}

export async function sendApproval(approvalId: string, approved: boolean): Promise<void> {
  const res = await fetch("/api/approve", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ approval_id: approvalId, approved }),
  });
  if (!res.ok) throw new Error(`Approval failed: ${res.status}`);
}

export async function streamAgentChat(
  params: {
    messages: { role: string; content: string }[];
    config: ModelConfig;
    workspace: string;
    enabled_tools: string[];
    require_approval: boolean;
  },
  onEvent: (event: StreamEvent) => void,
  signal?: AbortSignal
): Promise<void> {
  const res = await fetch("/api/chat/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
    signal,
  });

  if (!res.ok || !res.body) {
    const text = await res.text().catch(() => "");
    throw new Error(`Stream error (${res.status}): ${text}`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const parts = buffer.split("\n\n");
    buffer = parts.pop() ?? "";

    for (const part of parts) {
      const line = part
        .split("\n")
        .find((l) => l.startsWith("data:"));
      if (!line) continue;
      const jsonStr = line.slice(5).trim();
      if (!jsonStr) continue;
      try {
        const evt = JSON.parse(jsonStr) as StreamEvent;
        onEvent(evt);
      } catch {
        // Ignore malformed chunks
      }
    }
  }
}
