export type ProviderType = "hf_local" | "openai_compat";
export type QuantType = "none" | "nf4" | "fp4";
export type ThinkingEffort = "low" | "medium" | "high";

export interface ModelConfig {
  provider: ProviderType;
  hf_model_id: string;
  hf_quant: QuantType;
  enable_thinking: boolean;
  thinking_effort: ThinkingEffort;
  api_base_url: string;
  api_model: string;
  api_key: string;
  temperature: number;
  max_new_tokens: number;
}

export interface ToolEvent {
  id: string;
  name: string;
  arguments: Record<string, unknown>;
  output?: string;
  approved?: boolean;
  elapsed_s?: number;
  pendingApprovalId?: string;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  status?: string;
  tools?: ToolEvent[];
  error?: string;
  elapsed_s?: number;
}

export interface HealthStatus {
  ok: boolean;
  default_workspace: string;
  hf_local: {
    loaded: boolean;
    model_id: string | null;
    quant: string | null;
    device: string;
    vram_gb: number;
    load_seconds: number;
  };
}

export type StreamEvent =
  | { type: "step_start"; step: number }
  | { type: "status"; message: string }
  | { type: "token"; content: string }
  | { type: "step_text"; content: string }
  | { type: "tool_call"; id: string; name: string; arguments: Record<string, unknown> }
  | {
      type: "approval_required";
      approval_id: string;
      tool_call_id: string;
      name: string;
      arguments: Record<string, unknown>;
    }
  | {
      type: "tool_result";
      id: string;
      name: string;
      approved: boolean;
      elapsed_s?: number;
      output: string;
    }
  | { type: "done"; content: string; usage?: { elapsed_s?: number } }
  | { type: "error"; message: string };
