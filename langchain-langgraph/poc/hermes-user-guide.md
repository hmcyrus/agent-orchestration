# Hermes Agent — User Guide (Web-Verified Notes)

> Hermes Agent by Nous Research — an open-source AI agent with persistent memory ("the agent that grows with you").
> Notes below are compiled from web searches and official/community docs. Sources listed at the end of each section.

---

## 1. Keyboard Shortcuts (Windows)

### Desktop App

| Shortcut | Action |
|----------|--------|
| `Ctrl+K` | Open command palette (jump to any action / navigate by keyboard) |
| `Ctrl+N` | New chat |
| `Up` / `Down` | Cycle composer history (previous/next prompts) |
| `Ctrl` + zoom keys | Zoom UI in half-step increments |

- Shortcuts are **rebindable** via **Settings → Shortcuts panel**.
- The command palette (`Ctrl+K`) makes the app fully navigable without a mouse.

### CLI / Terminal

| Shortcut | Action |
|----------|--------|
| `Ctrl+Enter` | Insert newline for multi-line prompts (Windows Terminal, VS Code terminal, modern consoles) |
| `Esc` then `Enter` | Newline fallback for legacy `cmd.exe` |
| `Ctrl+X Ctrl+E` (or `/edit`) | Open configured editor to compose/edit a long prompt |
| `Alt+Enter` / `Ctrl+J` | Send multi-line input (works in any terminal) |
| `Ctrl+C` | Interrupt the agent mid-run |

**Tip:** Use **Windows Terminal** (free on Win 11) instead of legacy `cmd.exe` — older consoles don't honor `Ctrl+Enter` (they need the `Esc` then `Enter` fallback).

**Sources:**
- [Hermes Agent — Desktop App docs](https://hermes-agent.nousresearch.com/docs/user-guide/desktop)
- [Hermes Agent — Windows (Native) Guide](https://hermes-agent.nousresearch.com/docs/user-guide/windows-native)
- [Hermes Agent CLI cheat sheet (glukhov.org)](https://www.glukhov.org/ai-systems/hermes/hermes-agent-cli-cheatsheet/)
- [Hermes Agent GitHub repo](https://github.com/nousresearch/hermes-agent)

---

## 2. Performance Metrics with Ollama (token speed & tool calling)

### 2.1 Quick check at the Ollama layer (`--verbose`)

Run Ollama directly to confirm raw model speed:

```bash
ollama run hermes3 --verbose
```

After each response, the verbose output reports:

| Metric | Meaning |
|--------|---------|
| `prompt eval count` / `prompt eval rate` | Input tokens processed + **input** tokens/sec |
| `eval count` / `eval rate` | **Output** tokens generated + **generation** tokens/sec (this is your gen speed) |
| `total duration`, `load duration`, `eval duration` | Timing (nanoseconds) |

The same data is in the API response JSON (`total_duration`, `eval_duration`, `eval_count`, etc.) when calling `http://localhost:11434/api/chat` directly.

### 2.2 Hermes built-in metrics commands

```bash
hermes metrics throughput   # e.g. 5.2 tokens/second
hermes metrics latency      # e.g. p50=2.3s, p99=8.1s
hermes metrics models       # per-model usage counts
```

### 2.3 Tool-calling visibility (`config.yaml`)

Tool-call activity is controlled by the `display.tool_progress` setting:

```yaml
display:
  tool_progress: verbose   # full tool args + outputs (vs. compact/quiet)
```

Set to `verbose` to see each tool invocation, its arguments, outputs, and timing inline as the agent runs.

### 2.4 Production monitoring (Prometheus + Grafana)

```yaml
monitoring:
  prometheus: true
  metrics_port: 9090
  track_latency: true
```

Scrape with Prometheus and dashboard in Grafana.

### 2.5 Reference throughput numbers

Companion metrics people track for Hermes + Ollama agent loops:

- **Throughput:** ~12–15 tok/s on an RTX 3090; ~14 tok/s typical for agent loops
- **TTFT (time-to-first-token):** cold ~420 ms, warm ~340 ms
- **VRAM:** `nvidia-smi --query-gpu=memory.free --format=csv,noheader` (poll during runs)
- A conversation feels fluid at **15+ tok/s**

General Ollama hardware reference (tokens/sec, Q4_K_M):

| Hardware | 7–8B | 14B | 32B |
|----------|------|-----|-----|
| RTX 4090 (24 GB) | 60–80+ | 35–55 | 15–30 |
| RTX 3070 (8 GB) | 40–80 | — | — |
| CPU-only (Ryzen 9) | 5–15 | — | — |
| CPU offloading | 5–15 | — | — |

**Sources:**
- [Ollama API Usage docs (timing/metrics fields)](https://docs.ollama.com/api/usage)
- [Hermes Agent + Ollama Integration Guide (Markaicode)](https://markaicode.com/integrate/hermes-agent-with-ollama/)
- [Advanced Ollama Optimization for Hermes Agent (MeshWorld)](https://meshworld.in/blog/ai/agents/hermes-ollama-advanced-optimization/)
- [How to Monitor Ollama in Production (StackPulsar)](https://stackpulsar.com/blog/ollama-production-monitoring/)
- [Ollama `--verbose` / tokens-per-second feature discussion](https://github.com/ollama/ollama/issues/1806)
- [I Tested 6 Ollama Models On Hermes Agent (AI Profit Boardroom)](https://aiprofitboardroom.com/blog/best-ollama-model-hermes-agent/)

---

_Compiled 2026-06-28 from web search results. Verify against official Hermes Agent docs for your installed version, as commands and config keys may change._
