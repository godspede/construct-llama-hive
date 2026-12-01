# H2: the hive's resident serving path

Status: design, not built. Date: 2026-11-29. Scope: a plan only. It adds no code and needs no GPU or model load.

## 0. Decisions at a glance

| # | Question | Decision |
|---|---|---|
| 1 | Process model | Two processes. **`hive_resident`** (C++, new under `src/hive_resident/`) loads Inkling-2-Mini once, owns the one `llama_context` and every KV verb. **`hive.serve`** (Python, stdlib only) sits in front of it and holds policy: tokens, quotas, the leak firewall, the elastic scheduler, the Monitor, and the three client faces. |
| 2 | Primary wire contract | The hive's **native session protocol**, a runtime protocol: JSON-RPC 2.0, one JSON message per line, over a loopback TCP socket. Sessions hold resident KV. A turn appends, an edit is a KV verb, and generation streams per token. Palimpsest builds against it. |
| 3 | Other faces | **MCP** is how other agents and tools reach hive verbs: `inkling-hive-mcp` keeps its 15 `hive_*` tools, rewired onto resident sessions. The **OpenAI shim** (`POST /v1/chat/completions`) serves stock clients only. Using ordinary OpenAI-spec models is a client-side backend adapter (for example Palimpsest's model abstraction), not something the hive's wire carries. **ACP** is a later agent face (section 7.3), not part of the core and not in phase 1. |
| 4 | Ports | `8193` HTTP front (health, arena status, MCP, OpenAI shim). `8194` native protocol. `8195` engine-private, loopback only. The deterministic MCP keeps `8191` (section 7). |
| 5 | First demo slice | Phase 1: a resident session, streamed generation, and `clone` and `splice` on live KV. Its target is Palimpsest's per-character views. |
| 6 | H1 | Do not build it. Section 10 gives the reason and the one condition that would change that. |

## 1. What exists today

These facts set the design. Each was read from the tree at `c36124d`.

| Fact | Where | Consequence for H2 |
|---|---|---|
| `CliBridge.invoke` runs `[exe, "--mcp-op", tool]` once per call, with a 15 s timeout. | `hive/mcp_server.py:756-791` (timeout at `:772`) | Every call would load the model afresh, so nothing persists. |
| **No `*_cli` implements `--mcp-op`.** Each `parse_args` throws `unknown argument`, so a resolved binary exits `rc=2` (`hive_swarm_cli.cpp:800`, `board_cli.cpp:904`). | `git grep mcp-op` hits only `mcp_server.py:766` | `--live-engine` mirrors nothing today. H2 replaces the bridge; it does not extend it. |
| `HiveState.call_tool` holds one `RLock` for the whole tool call. | `mcp_server.py:822`, `:1073` | That is fine for bookkeeping, but it must never be held across a generation. |
| The `Session` class counts tokens with `count_tokens` (an approximation), not the real tokenizer. | `mcp_server.py:215`, `:396-427` | In resident mode the engine reports true counts and block spans. |
| `kv_arena_cli` opens **one** unified context per run and executes a JSONL op script against it: `create`, `append`, `slice`, `splice`, `clone`, `resize`, `swap_save`/`swap_load`, `save_global_kv`/`inject_global_kv`, `defrag`, `query`, and more. It keeps a host token mirror per seq, budgets, and a DRAM and NVMe `.ikv` pool. | `src/kv_arena/kv_arena_cli.cpp:166-200` (`Eng`), `:2420` (`dispatch`), `:2627` (op loop) | **This is already a resident engine whose input happens to be a file.** H2 turns its op loop into a socket loop and adds a decode scheduler. |
| `op_query` already does greedy generation on a session, from cached logits. | `kv_arena_cli.cpp:2290` | The generation primitive exists. It needs sampling, streaming and batching. |
| Truncation clears the whole sequence and restores the kept prefix through a scratch seq, because `n_rs_seq = 0` makes a partial `seq_rm` fail. | `kv_arena_cli.cpp:1192-1222` (`rebuild_suffix`), `kv_arena.hpp` header | An edit behind the cursor costs a re-decode of up to `W = 1024` tail tokens. It cannot be done in the middle of a decode step. |
| The scratch seq is `n_seq_max - 1`. | `kv_arena_cli.cpp:429` | Slots are scarce: 8 seqs give 7 sessions, or 6 once the board takes seq 0. |
| `decode_step` batches one token for each of many seqs in a single `llama_decode`. `greedy_generate` and `spec_generate` are the only generation loops in `hive_engine`. | `hive_swarm_cli.cpp:95-125`, `:300-391` | They are the seed for continuous batching. E48 measured `30.3 -> 71.3 tok/s` going from 1 slot to 4. |
| Implants go in through `llama_context_params::cb_eval`, set **when the context is created**. The hooks match on `(seq_id, pos)` per ubatch column. | `src/implants/implant_cli.cpp:147`, `implant_hook.hpp:43-120` | A disarmed hook reads 0 tensors (E50), but a non-null `cb_eval` still makes the scheduler call back on every graph node, wrap splits in graph views (which disables CUDA graph reuse) and synchronize per split. So the callback must be null whenever no implant is active; `llama_context` re-applies `cparams.cb_eval` on each graph build, so toggling it between decode steps works. |
| Board_KV uses seq 0 as the board, at positions `[0, 32768)`. Readers keep their private positions at `>= 32768`. | `src/board/board_kv.hpp:30-39` | A session must be created as a board reader. That layout cannot be retrofitted without a re-prefill. |
| `ElasticHiveScheduler` is a tested state machine (`R/G/Y/P/Q/S`). It posts `flush` and `swapin` jobs to an I/O queue. M12 drove it on a fake clock *beside* a separate `kv_arena_cli` run, never wired to it. | `hive/scheduler.py:1-60`, `:448-480`; `bench/verify_m12_*` | H2 gives those jobs real engine verbs. |
| M11 drives carve-up by writing a JSONL script and running `kv_arena_cli --in`. M13 tests the MCP with no model at all. | `bench/verify_m11_live_carve_up.py:549-566`, `bench/verify_m13_elastic_mcp.py` header | No test today covers carve-up while generating. H2 adds the first one. |
| CI runs only `python -m pytest -q tests`. No C++ is built in CI. | `.github/workflows/ci.yml` | C++ correctness needs the GPU verifiers. The CPU tests cover the protocol, policy and pure arithmetic, as `hive/arena.py` already mirrors `kv_arena.hpp`. |

## 2. Process model

### 2.1 The choice

```
 Palimpsest ──native JSON-RPC (8194)──┐
 MCP clients ──HTTP /mcp (8193)───────┤   hive.serve (Python, stdlib)
 stock clients ─/v1/chat (8193)───────┤   policy · quotas · leak firewall · scheduler · Monitor
                                      └──engine protocol (8195, loopback)──> hive_resident (C++)
                                                                              one model · one context
                                                                              decode loop · every KV verb
```

**`hive_resident`** is one C++ process. It loads `Inkling-2-Mini-IQ4_NL.gguf` once, with the flags the verifiers already use: `LLAMA_LOAD_MODE_NONE`, `n_gpu_layers = 999`, Q8_0-first cold MoE. It opens one unified hybrid iSWA context (`--kv-unified`) with flash attention. `cb_eval` is **not** installed at startup: the engine sets it only while an implant is active (section 8.4). One **engine thread** owns that context. It runs a loop: drain the control queue, then make one batched decode step across every generating session, then emit token events. Every KV verb runs on that thread, between steps. No other thread ever touches `llama_context`.

**`hive.serve`** is the Python front. It grows out of `hive/mcp_server.py`: `HiveState`, `TokenQuotaPolicy`, the leak firewall and `Monitor` stay as they are. It spawns `hive_resident` or attaches to a running one, and replaces `CliBridge` with an `EngineClient` that talks over the engine socket.

### 2.2 Why this split, and not another

| Option | Verdict | Reason from the code |
|---|---|---|
| **C++ engine + Python front over a socket** (chosen) | yes | The KV verbs already exist in C++ against `llama_memory_t`, and their API is already JSON-in, JSON-out (`dispatch(Eng&, const json&)`). The policy layer already exists in Python and is tested: M13 passes 88/88 protocol checks plus the rogue-denial matrix. The split reuses both and rewrites neither. |
| Python drives the engine through a binding (`llama-cpp-python`, pybind11 or ctypes) | no | The hive links a **patched** llama.cpp (the relay-fa tree, with `n_rs_seq`, `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY` and the inkling2-loop graph), so a stock binding would not match it. `cb_eval` fires per graph node, and a decode has 11,922 nodes (E50), so a Python callback would take the GIL thousands of times per token. A custom pybind module would tie the CUDA/MSVC build to one Python ABI. A Python decode loop would also compete with the HTTP threads for the GIL. |
| One C++ process that also does HTTP, auth and quotas (cpp-httplib is vendored with llama.cpp) | no | It would rewrite the tested policy layer in C++. The Python hop costs about 0.1 ms per event against a 14-33 ms decode step at 30-71 tok/s, so it is not the bottleneck. Phase 0 proves this (section 9). |
| Reuse `llama-server` and add hive verbs to it | no | That is H1 under another name. Its slot model and `cache_prompt` own the KV, which is exactly what the hive must own. |
| Engine as a stdio child of the front (no engine port) | no, but kept as an option | It is simpler, but a crash or upgrade of the front would cost a model reload (1-2.5 min per `relay/SWARM.md`) and lose all live KV. A loopback socket lets the front restart while the engine keeps its sessions. The engine stores an opaque `meta` blob per session (owner token id, tier, channels), and the front rebuilds its tables from `_engine/sessions` on reconnect. |

### 2.3 What moves where

| Part | Today | H2 |
|---|---|---|
| `Eng`, op handlers, DRAM/NVMe pool | `kv_arena_cli.cpp` (a single file) | Split out into `src/kv_arena/kv_arena_core.{hpp,cpp}`. `kv_arena_cli` becomes a thin JSONL runner over it, so M2/M9/M11/M14 keep working unchanged. |
| Multi-seq `decode_step`, `spec_generate` | `hive_swarm_cli.cpp` | Moved into the core as the batch builder and an optional speculative path (phase 6). |
| `ImplantEngine`, `cb_eval` | `implant_hook.hpp`, `implant_cli.cpp` | Header reused. The engine sets `cb_eval` only while an implant is active and resets it to `nullptr` otherwise (section 8.4). `ImplantEngine::batch` must handle several ubatches per decode (P3). |
| Board post and distribution | `board_cli.cpp` | Ported into the core as verbs (phase 4). |
| Neuralese inject (embd batches) | `neuralese_cli.cpp` | Ported in phase 5. An embd batch is a separate `llama_decode` between token steps. |
| Chat templating | `llama-server --jinja` | The engine links llama.cpp's `common` (already built in the relay-fa tree for `llama-server`) and renders with `common_chat_templates_apply`, so prompts match byte for byte what Palimpsest gets today. |
| Sampling | greedy only | A `llama_sampler` chain from core `llama.h`: temp, top-k, top-p, min-p, penalties, seed, grammar. |
| `CliBridge` | `mcp_server.py` | Deleted in resident mode, since it mirrors nothing (section 1). The deterministic mode stays for CI. |

## 3. The native protocol (the primary contract)

The hive is a model runtime, so its contract speaks in sessions, blocks, KV verbs and tokens. It is not an agent protocol and not a chat-completion API. Those are faces built on it (section 7).

### 3.1 Shape

- JSON-RPC 2.0. Each message is one line of UTF-8 JSON with no embedded newlines, sent over a loopback TCP socket on `8194`. JSON-RPC gives request ids, notifications and error codes, and the MCP adapter already speaks it, so the front reuses its parser.
- Auth: the first call, `hello`, carries a bearer token. The front maps it to a tier, exactly as `TokenQuotaPolicy` does today. An unauthenticated socket can call only `hello`.
- `hello` returns the protocol version, the verb list for this build and phase, and the model facts: `inkling-2-mini`, `n_ctx`, `n_seq_max`, the window `W`, and the cell alignment.
- One socket can hold many sessions. Notifications carry `sessionId`, so a client such as Palimpsest runs a whole scene over one connection.

### 3.2 Verbs

| Verb | Params (abridged) | What the engine does | Phase |
|---|---|---|---|
| `session.create` | `budget` (cells, aligned to 32), `blocks?`, `channel`, `visibleChannels`, `boardReader?`, `pin?` | Take a seq, prefill the initial blocks, and return `sessionId` plus the block spans. | 1 |
| `session.append` | `sessionId`, `blocks: [{id?, role?, text \| tokens, template?: true}]` | Tokenize, then prefill only the new tokens at the cursor. Returns the span of each block. | 1 |
| `session.generate` | `sessionId`, `maxTokens`, `sampling`, `stop`, `grammar?`, `coalesceMs?` (default 0) | Join the continuous batch. Emit one event per token, or one per `coalesceMs` window. The generated text becomes a block with an id. Returns `stop`. | 1 |
| `session.turn` | `sessionId`, `user`, then the generate params | Sugar for an `append` of a templated user turn followed by `generate`. | 1 |
| `session.cancel` | `sessionId` | Stop at the next step. KV keeps every token already emitted. | 1 |
| `session.splice` | `sessionId`, `blockId`, `text \| tokens`, `mode: replace \| insert_before \| insert_after` | Edit behind the cursor: keep the prefix, re-decode the seam (R = 64) and the tail. | 1 |
| `session.slice` | `sessionId`, `fromBlock \| atToken` | Truncate at a block or token boundary (`rebuild_suffix`). | 1 |
| `session.clone` | `sessionId`, `atBlock?`, `budget?`, `ephemeral?` | `seq_cp(src, dst, 0, -1)` into a new seq. Cells are shared, not copied. Without `atBlock` it is a full-cursor clone, allowed mid-generation. With `atBlock` before the cursor, the engine clones the whole seq, then cuts the destination with `rebuild_suffix`; it is rejected while the source generates (section 8.3). | 1 |
| `session.drop` | `sessionId` | Free the seq and its cells. | 1 |
| `session.resize` | `sessionId`, `budget`, `force?` | Grow in place. A shrink below the fill needs `force`, which slices. | 1 |
| `session.load` | `sessionId` | Re-attach to a session that is resident, parked or swapped. If its KV is gone, rebuild it from the block log. | 2 |
| `arena.status`, `arena.subscribe` | | Cells per session, free cells, VRAM, and each session's scheduler state. Subscribe streams the changes. | 1, 2 |
| `kv.swap` | `sessionId`, `to: dram \| nvme`, or `from` | Save to or load from the `.ikv` pool, off the engine thread. | 2 |
| `kv.pool` | | List the `.ikv` entries with tier and size. | 2 |
| `tool.yield`, `tool.resume` | `sessionId`, `result` | Park a session that waits on a tool. Resume appends the result and continues. | 2 |
| `session.pin` | `sessionId`, `pinned` | Exempt the session from scheduler eviction. | 2 |
| `implant.attach`, `implant.detach` | `sessionId`, `implant` (kind, tensor, layers, vector ref, scale) | Arm a hook for this seq from the next step. | 3 |
| `board.post` | `boardId`, `text`, `readers?` | Encode once on the board seq, then distribute to each reader by `seq_cp`. | 4 |
| `neuralese.send` | `from`, `to`, `layer`, `span` | Copy hidden states into the target as an embd batch. | 5 |
| `monitor.inspect`, `monitor.tee` | `sessionId`, `probes` | Read probe tensors. Tee streams them per token. | 5 |

`stop` is one of `end`, `max_tokens`, `stop_string`, `cancelled`, `tool_call`, `budget_full`, `preempted` or `yielded`.

### 3.3 Blocks

A session is an ordered list of **blocks**. Each block has an id the client may choose (`system`, `tools`, `style`, `turn-17`), a role, and the token span the engine reports. The engine keeps the block table beside its host token mirror, so the client never diffs a transcript and never needs the tokenizer. Every verb that edits by position takes a `blockId` instead. The block log (ids, roles, text) is the durable record. It is small, the front writes it to disk, and it can rebuild a session after an engine crash.

### 3.4 Events

All events are one notification, `session.event`, with `sessionId` and `kind`:

| `kind` | When | Payload |
|---|---|---|
| `token` | Each generated token, or each `coalesceMs` window | `text`, `tokenIds`, `pos`, `channel: answer \| thought`, optional `logprobs` |
| `block` | A block closes | `blockId`, `span` |
| `tool_call` | The model emits a tool call | name, arguments, call id |
| `state` | The scheduler moves the session | `R/G/Y/P/Q/S` and the reason |
| `budget` | The fill passes 90% | `used`, `budget` |
| `probe` | Monitor tee | tensor name, layer, summary stats |

`channel: thought` marks tokens inside the model's `<think>` span, so a client can show or hide reasoning without parsing it.

### 3.5 What each choice buys

| Choice | Saving against a re-sent transcript | Source |
|---|---|---|
| A turn appends to resident KV | It prefills only the new turn. At 100k of context and about 1,100 tok/s prefill, a re-send costs about 90 s; appending a 200-token turn costs about 0.2 s. | E60 prefill rate |
| Edits are KV verbs (`splice`, `slice`) | It re-decodes the seam plus at most a W = 1024 tail: under 1 s at 1,100 tok/s, whatever the session length. A re-send rebuilds everything from the edit point on. | `rebuild_suffix` |
| `clone` | `seq_cp` shares the cells: 0 bytes copied and no prefill. k branches over one prefix cost one prefix. A transcript API pays k full prefills. | E49 shared-cell pinning |
| `board.post` | One encode, then about 3 ms of `seq_cp` per reader. A transcript API encodes the post once per reader. | E51 |
| Swap to DRAM or NVMe | Swap-in takes 21.6 ms at 32k from DRAM, against about 30 s of re-prefill. | E55, E58 |
| One persistent socket | No per-request HTTP, no transcript JSON to parse, no tokenizer pass over history. | |
| Streamed per-token events | A token reaches the client as soon as it is sampled. `coalesceMs` trades latency for fewer messages. | |

### 3.6 Tool calls

The client runs the tools. Generation stops with `stop: tool_call` and a `tool_call` event. The session enters grace, then yields if the result is slow (E58: yield in 25.93 ms, swap-in in 6.84 ms from DRAM). The client sends the result with `tool.resume`, or calls `session.turn` again, which resumes.

## 4. Palimpsest on the native protocol

Palimpsest needs two things: a view per character (each character sees the shared world plus only what it knows), and blocks it can swap (system prompt, tool list, style guide) without paying for a rebuild. Both map onto native verbs.

| Palimpsest need | Native verbs | Cost |
|---|---|---|
| Shared world prefix (setting, rules, cast list) | `session.create` for the scene, with blocks `system`, `world`, `cast`, `style` | One prefill, once per scene |
| A view per character | `session.clone` of the scene, then `session.append` of a private block (`channel = <character>`, `visibleChannels = public + own`) | 0 bytes copied for the shared prefix; the private block alone is prefilled. The clone is at the cursor. A view forked at an earlier block (`atBlock`) pays a `rebuild_suffix` on the copy and waits until the source is idle (section 8.3). |
| A public scene beat that every character sees | Phases 1-3: `session.append` to each view. From phase 4: one `board.post` with every view as a reader. | Phase 1: one encode per view. Phase 4: one encode, plus about 3 ms per reader. |
| A private beat (a whisper, a secret) | `session.append` to that one view | Only that view pays. The leak firewall refuses a block whose channel the view cannot see. |
| A character speaks | `session.turn` or `session.generate` on that view, streamed | Only new tokens. Up to 6 views decode in one batch. |
| Swap the style guide or tool list | `session.splice` with `blockId: style` and `mode: replace` | Seam plus tail, at most about W = 1024 tokens of re-decode |
| Retcon a past beat | `session.splice` or `session.slice` by the beat's `blockId` | The same: bounded by W, not by scene length |
| Judge, writer or summariser | `session.clone` with `ephemeral: true`, generate, then `session.drop` | Free prefix; the cells go back on drop |
| A character's voice | Phase 3: `implant.attach` with that character's Coda `l_out-18..23` voice vector. E60 swapped voices in 1.5-1.8 ms. | No re-prefill |
| More characters than slots | The scheduler parks idle views to DRAM (`kv.swap`) and swaps them in on their next turn | 21.6 ms at 32k from DRAM (E55) |

A scene's whole state is the scene session, its clones, and their block logs. Palimpsest can save a scene by swapping every view to NVMe and storing the block logs. Loading it back is `session.load` per view.

Palimpsest keeps its own model abstraction. When it runs against an ordinary OpenAI-spec model, that adapter re-sends transcripts as it does today. The hive's wire never carries that case.

## 5. The MCP adapter

MCP is how other agents and tools reach hive verbs. `inkling-hive-mcp` keeps its 15 `hive_*` tools and its HTTP `/mcp` and `/rpc` paths, now on `8193` in resident mode. Each tool becomes one native verb on a resident session.

| MCP tool | Native verb |
|---|---|
| `hive_create_session` | `session.create` |
| `hive_clone_session` | `session.clone` |
| `hive_resize_session` | `session.resize` |
| `hive_slice_context`, `hive_splice_context` | `session.slice`, `session.splice` |
| `hive_swap_kv` | `kv.swap`. It now writes a real binary `.ikv` plus a JSON sidecar instead of the `hive-kv/v1` JSON snapshot. |
| `hive_tool_yield`, `hive_tool_resume` | `tool.yield`, `tool.resume` |
| `hive_pin_vram` | `session.pin` |
| `hive_arena_status` | `arena.status` |
| `hive_single_shot_tool` | `session.clone` (ephemeral) + `session.generate` with `grammar` + `session.drop` (phase 3) |
| `hive_attach_implant` | `implant.attach` (phase 3) |
| `hive_post_board` | `board.post` (phase 4) |
| `hive_send_neuralese` | `neuralese.send` (phase 5) |
| `hive_monitor_inspect` | `monitor.inspect` (phase 5) |

The 15 tools have no append, generate or drop. Resident mode adds `hive_append`, `hive_generate` and `hive_drop_session`, so that an MCP agent can run a turn. They are additive and leave the existing 15 unchanged.

The deterministic mode (no engine, approximate token counts) stays the default on `8191`, so M13 and the CPU tests run unchanged.

## 6. The OpenAI shim

`POST /v1/chat/completions` (with SSE when `stream: true`) and `GET /v1/models` (`inkling-2-mini`) on `8193`. It exists so that stock clients work, nothing more.

How it maps: each request is matched to a resident session by longest token-prefix against the host mirrors (an LRU of shim sessions). The shim slices that session back to the common prefix, appends the rest, and generates. With no match it creates an ephemeral session. A client can pin its session with an optional `hive_session` field.

| Cost of the shim | Why |
|---|---|
| The whole transcript is sent and tokenized on every call | The API has no session. Tokenizing 100k tokens costs tens of ms on the CPU before any GPU work. |
| An edit anywhere rebuilds from the edit point | The shim sees a changed transcript, not a block edit. It cannot use `splice` with a seam, so it slices and re-prefills the whole rest. |
| No clone, board, implant, swap or pin | The API has no words for them. |
| Prefix matching can miss | A template change or a reordered system prompt breaks the prefix, and the call pays a full prefill. |
| Reasoning goes in `reasoning_content` | This matches llama-server's `--jinja` output, which Palimpsest already parses. |

## 7. Ports and later faces

### 7.1 Ports

| Port | Who | Bind | Notes |
|---|---|---|---|
| `8191` | deterministic MCP (today's default) | loopback | Unchanged. The relay eval `llama-server`s also use 8191, so the resident front does not. |
| `8193` | `hive.serve` HTTP: `/health`, `/api/hive/arena`, `/mcp`, `/rpc`, `/v1/*`, and an arena SSE stream from phase 2 | loopback by default | `/health` returns `loading`, `ready`, `degraded` or `engine_down`, with 503 unless `ready`. |
| `8194` | native protocol | loopback by default | |
| `8195` | `hive_resident` engine protocol | loopback only, with a shared secret | Only the front connects. |

Ports 8193-8195 are unused in the repo today.

### 7.2 Ordinary OpenAI-spec models

A client that wants to use either the hive or an ordinary hosted model keeps that choice in its own backend adapter, as Palimpsest's model abstraction does. The hive does not proxy other models.

### 7.3 ACP: a later agent face

Agent Client Protocol connects an editor (Zed, JetBrains and the like) to a coding agent that runs its own loop. It sits at the agent layer, so it is not a runtime or KV protocol, and the hive's core is not designed around it. (Agent Client Protocol, not IBM's Agent Communication Protocol, which is agent-to-agent REST and has been folded into A2A.)

An ACP agent built on the hive would most likely be Palimpsest or a hive orchestrator agent. It would be a separate process that speaks ACP over stdio to the editor and the native protocol to the hive:

| ACP | Hive behind it |
|---|---|
| `session/new`, `session/load` | `session.create`, `session.load` |
| `session/prompt` | `session.turn`, with tools run by the agent through its `mcpServers` and `session/request_permission` |
| `session/update` `agent_message_chunk` / `agent_thought_chunk` | `token` events, split by `channel` |
| `session/cancel` | `session.cancel` |
| hive extras (clone, splice, board, implant) | ACP `_`-prefixed methods and `_meta` fields, advertised at `initialize` |

Not in phase 1. It needs no engine change, only the native protocol, so it can be built whenever an editor use case appears.

## 8. Live-KV semantics

### 8.1 The step boundary is the only lock

The engine thread alternates two things: **apply the control queue**, then **decode one batched step**. Every verb waits in the queue for the next boundary, at most one step (14-33 ms at 30-71 tok/s), or one prefill chunk. No verb ever runs during a `llama_decode`, so the engine needs no lock around `llama_context`.

The front's `RLock` covers check-and-reserve only: quota, firewall, budget arithmetic and the session table. It is released before the verb is sent and is never held across a stream. A generation is a ticket the front tracks, not a lock it holds.

### 8.2 Session states in the engine

| State | Meaning | Can enter from |
|---|---|---|
| `idle` | Resident, not generating | any |
| `prefilling` | Its append is being chunked into batches | `idle` |
| `generating` | In the decode batch | `idle`, `prefilling` |
| `yielded` | Waiting on a tool, resident or parked | `generating` (stop `tool_call`) |
| `swapping` | Its `.ikv` is being written or read | `idle`, `yielded` |
| `parked` | Not resident; it lives in DRAM or NVMe | `swapping` |

The Python scheduler's `R/G/Y/P/Q/S` maps onto these: R and G to `idle`/`generating`, Y to `yielded`, P to `parked`, Q to a front-side queue, S to `swapping`. The scheduler decides; the engine carries it out.

### 8.3 Verbs on a session that is generating

| Verb | Behaviour | Why |
|---|---|---|
| `clone` (full cursor) | Allowed. At the boundary it copies `[0, n)` and the cached logits, so the clone can generate from exactly where the source stands. A mid-thought fork. | `seq_cp(src, dst, 0, -1)` is a metadata copy, and the logits are already on the host. |
| `clone` with `atBlock` before the cursor | Rejected with `busy` while the source generates. When the source is idle it runs as a full clone followed by `rebuild_suffix` on the destination. | `llama_memory_recurrent::seq_cp` ignores `p0` and `p1`: it aliases the source's recurrent tail (the shortconv state at the cursor `n`). So `seq_cp(src, dst, 0, cut)` would pair KV `[0, cut)` with shortconv state from `n`, a silent corruption. Rebuilding the destination restores a consistent state through the scratch seq. We choose reject-while-generating over a rebuild mid-generation because the rebuild is multi-step work that would stall the batch, and Palimpsest forks at the cursor. A fork at an earlier block waits for the turn, or the client cancels first. |
| `resize` (grow) | Allowed | It changes only the budget arithmetic. |
| `append` | Queued until the turn ends | Appending into a running generation would interleave text. |
| `splice`, `slice`, `resize` (shrink), `kv.swap` load | Rejected with `busy` (JSON-RPC error, HTTP 409) by default. `onBusy: queue` waits for the turn to end; `onBusy: interrupt` cancels the turn first. | They rewrite cells the decode is reading. `rebuild_suffix` takes several steps of work. |
| `kv.swap` save | Allowed. The device-to-host copy finishes **synchronously** at the boundary, before the next `llama_decode` mutates the recurrent tail. Only the NVMe write goes to the I/O thread. | A snapshot does not change the session, but an async copy would race the next decode. |
| `tool.yield` | Rejected | Only a session stopped at `tool_call` can yield. |
| `implant.attach`, `.detach` | Takes effect from the next step; the first attach sets `cb_eval`, the last detach resets it to `nullptr`. The event reports the first `pos` it covered. | The hooks are read per ubatch. A rollback of an attach needs a PARTIAL_ONLY snapshot taken before it (E50). |
| `board.post` | Allowed for reader sessions; it lands at the boundary | The reader's private band is untouched (E51: 0 private KV invalidated). |
| `neuralese.send` | Queued to the boundary, as its own embd `llama_decode` | A `llama_batch` holds tokens or embeddings, not both. |
| `drop` | Cancels the turn, then frees the seq | |

### 8.4 Batching

- **Continuous, decode first, two decodes per tick.** Inkling's hybrid memory splits batches with `split_equal`, and the recurrent memory asserts `ubatch.equal_seqs()`, so one `llama_batch` cannot mix decode tokens with a prefill chunk (it would peel one prefill token into a multi-seq ubatch and run the rest in a second). When a prefill is pending, a tick issues two explicit `llama_decode` calls: (1) the decode batch, `B_decode x 1` tokens, one per `generating` session; then (2) one prefill chunk of 128-256 tokens for one `prefilling` session (`1 x chunk`). Without pending prefill it is one call. A long append never stalls the streams (no head-of-line blocking), and each call is one ubatch, so `ImplantEngine::batch` stays 1:1 with a decode.
- **CUDA graphs.** The stock key is `nodes[0]` alone, so every shape change (`B=4` to `chunk=256`, a join or a leave) resets graph warm-up (about 150 ms per transition), and interleaved prefill and decode would never warm up. P1 carries a 3-line patch keying on `(nodes[0], n_nodes, n_tokens)`. E48 measured 4 slots at 71.3 tok/s together against 30.3 tok/s for one.
- **Implants split the batch.** While any implant is active, `cb_eval` is set, which forces a per-node CPU callback, disables CUDA graph reuse and synchronizes per split, so every seq in that ubatch slows. With no implant active, `cb_eval` is `nullptr` and none of that is paid. The engine must also never assume one ubatch per decode when an implant is armed. Sessions with an armed implant decode in their own ubatch, so the rest keep their speed. Phase 3 measures whether the split is worth its cost.
- **Batching changes numerics.** A token's logits can differ in the last bits with batch size. Parity checks therefore run one stream at a time. Batched runs check a teacher-forced top-1 agreement rate, not byte equality (risk 10).
- **Sampling** is per session: its own `llama_sampler` chain and seed.

### 8.5 Seq layout and slots

| Seq | Use |
|---|---|
| 0 | The board (phase 4). Before phase 4 it is an ordinary session. |
| 1 .. n-2 | Sessions |
| n-1 | Scratch for `rebuild_suffix` |

At `n_seq_max = 8` that is 6 resident sessions with the board, or 7 without it. `n_seq_max` is fixed when the context is created. Phase 1 measures VRAM at 8, 12 and 16, and the scheduler parks whatever does not fit.

### 8.6 Budget full

When a session's fill reaches its budget, generation stops with `stop: budget_full` and a `budget` event. The client chooses what to do: `resize`, `slice`, or a summary `splice`. The engine never truncates on its own.

### 8.7 Crash safety

The engine holds live KV only in VRAM and the `.ikv` pool. If it dies, the front marks every session `lost` and `/health` reports `engine_down`. The front restarts the engine and rebuilds each session from its block log on its next `session.load`. The OpenAI shim keeps nothing; its client re-sends the transcript.

## 9. Phases

The rules for every phase:

- **CPU tests** live in `tests/test_h2_*_unit.py`. They run in CI with `pytest -q tests`, and they never load a model or make an LLM call. They drive the front against a `FakeEngine`, a Python stand-in that speaks the engine protocol and keeps a fake token mirror.
- **GPU verifiers** live in `bench/verify_h2_p<N>_*.py`. They are run by hand under `hive/gpu_lock.py` and write a JSON report. Each one aborts if the card already uses more than 3,000 MiB before it starts.
- **VRAM figures** are whole-card `nvidia-smi memory.used` on the 24 GB 3090 Ti, including the 2.6 GB the desktop holds. The gate for every phase is a peak of 22,500 MiB or less.

| Phase | Builds | CPU unit tests | GPU verifier and gates | Expected whole-card VRAM |
|---|---|---|---|---|
| **P0** protocol | The schema and golden JSONL transcripts for the native protocol. `hive.serve` with `EngineClient` and `FakeEngine`. Ports and `/health`. | Schema round-trip; block-table arithmetic; verb-on-busy matrix (section 8.3); firewall on `append`; quota per tier; front hop under 1 ms p99 per event against `FakeEngine`. | None, since no model is loaded. | 0 |
| **P1** resident chat | `kv_arena_core` split out. `hive_resident` with `create`, `append`, `generate` (streamed, sampled), `turn`, `cancel`, `clone`, `splice`, `slice`, `resize`, `drop` and `arena.status`. The OpenAI shim. The Palimpsest per-character views (section 4). | Shim prefix-matching; event framing; engine-protocol golden files; the `FakeEngine` Palimpsest scene. | `verify_h2_p1_resident_chat.py`. Model loaded once, with a constant engine pid across every call. Greedy single-stream tokens identical to a `kv_arena_cli` `query` on the same prompt. Turn 2 decodes only new tokens. 4 clones of a prefix add no prefix cells. `splice` output identical to a full prefill of the edited text. 4 streams give at least 1.8x the tok/s of one. 0 cells leaked after `drop`. Config: `n_ctx = 262144`, `n_seq_max = 8`, `--kv-unified`, q4_0 K and V, `n_batch = 256`, 4 cold MoE layers (`--cold-moe-layers`, configurable). Also: the CUDA graph key patch (`(nodes[0], n_nodes, n_tokens)`, 3 lines); 2 independent prompts batched against solo, with no cross-sequence leak under `--kv-unified`; teacher-forced batched top-1 per risk 10. | About 18.5-19.0 GiB peak (breakdown below) |
| **P2** elastic | The scheduler wired to the engine: real `kv.swap` to the `.ikv` pool (DRAM and NVMe), `tool.yield`/`resume`, `session.load`, `pin`, arena SSE. MCP resident mode (section 5). | Scheduler with real job types against `FakeEngine`; MCP-tool-to-verb mapping; block-log rebuild. | `verify_h2_p2_elastic_live.py`. A resumed session continues token-exact. DRAM swap-in at 32k in 25 ms or less. Carve-up while 3 streams generate. M13's checks pass against the resident engine. | P1 ±0.3 GiB, plus host RAM within the 6 GiB guard |
| **P3** implants | `cb_eval` armed per session, `implant.attach`/`detach`, grammar sampling, `hive_single_shot_tool`, voice implants for Palimpsest. | Implant spec validation; split-batch planner; `cb_eval` is null with no active implant; multi-ubatch decode in `ImplantEngine::batch`. | `verify_h2_p3_implants_live.py`. 0.0 drift after detach (E50). A co-batched session without an implant matches its solo tokens. Voice swap in under 5 ms. | P1 + 0.2 GiB at most |
| **P4** board | Board seq 0, `board.post`, reader sessions, Palimpsest scene beats as posts. | Position bands; reader set; firewall on posts. | `verify_h2_p4_board_live.py`. 0 private KV invalidated (E51). Distribution in about 3 ms per reader. | P1 + 0.3 GiB (the board's 32k band) |
| **P5** neuralese and Monitor | `neuralese.send` as an embd decode, `monitor.inspect`/`tee`. | Event framing; probe throttling. | `verify_h2_p5_neuralese_monitor.py`. Neuralese parity with `neuralese_cli`. A tee at 1 event per token costs under 10% tok/s. | P1 + 0.2 GiB |
| **P6** scale | Live M14 infill, the WHT-KV4 pool, `spec_generate`, `n_ctx = 524288`. | Pool tier arithmetic. | `verify_h2_p6_scale.py`. Spec decode lossless against greedy. 524k with 4 streams. Limit: while a cloned cell has more than one `seq_id`, the recurrent memory refuses partial rollback even with `n_rs_seq > 0`, so `spec_generate` cannot roll back on a session that shares cells with a clone; it must fall back to full `rebuild_suffix` or run on unshared sessions. | About 21.8 GiB peak (E60), close to the gate. Run with nothing else on the card. |

**P1 VRAM breakdown** (exact GGUF math, whole card):

| Part | GiB |
|---|---|
| GGUF weights | 16.41 |
| minus 4 Q8_0 cold MoE layers (`blk.20..23`, 1032.8 MiB each) | -4.03 |
| GPU weights | 12.37 |
| Global KV (262k, q4_0, 8 passes) | 2.25 |
| SWA KV (`n_seq_max = 8`) | about 0.44 |
| Compute buffers | about 0.8 |
| Desktop | 2.6 |
| **Total** | **about 18.5-19.0** |

`n_seq_max = 12` or `16` adds only about 0.22 or 0.45 GiB. `--cold-moe-layers` stays configurable: 0 for contexts up to 64k (about 58 tok/s), 4 for 256k (about 30 tok/s).

Phase 1 is the first demo: Palimpsest running a scene on resident KV with streamed per-character views.

## 10. H1's role

H1 would put `llama-server` in front of the model as a stopgap. **Recommendation: do not build it.**

| Point | Why |
|---|---|
| H1 and H2 cannot share the card | Each loads the whole model, and one load already takes most of the card (about 18.5 GB at a 16k context with q8 KV). One card holds one. So H1 must be torn down before H2 runs, and none of its code carries over. |
| It sets the wrong contract | Clients written against `llama-server` assume re-sent transcripts. The steer is clear: no compatibility at the cost of efficiency. |
| It shows none of the hive | Clone, splice, board, implants and swap all live outside `llama-server`'s slot model. The demo needs H2. |
| The shim covers its one use | Stock clients get `/v1/chat/completions` from phase 1. |

**The one fallback:** if phase 1 slips past about two weeks, add a `passthrough` backend behind the OpenAI shim that forwards to a `llama-server`. That is a day of work or less, and it is deleted when phase 1 lands.

## 11. Risks and open questions

Each item carries a recommendation. Items marked **(operator)** need a decision; section 12 collects them.

| # | Risk or question | Recommendation |
|---|---|---|
| 1 | **The patched fork.** `hive_resident` depends on the relay-fa llama.cpp tree (`n_rs_seq`, PARTIAL_ONLY, the inkling2-loop graph). An upstream rebase can break it. | Pin the fork's commit in the build. Run the P1 verifier after every bump. Keep the engine's use of llama.cpp to `llama.h` plus `common`'s chat templates. |
| 2 | **Chat template and reasoning.** The engine must render prompts exactly as `llama-server --jinja` does, and split `<think>` spans. | Link `common` and use `common_chat_templates_apply`. P1 checks that the rendered prompt is byte-identical to `llama-server`'s `/apply-template` on 5 golden conversations, offline before the GPU run. |
| 3 | **Sampling parity.** A Palimpsest output may differ from today's `llama-server` even with the same seed. | Use the same core `llama_sampler` chain and order as `common_sampler`. Gate only on greedy parity. Accept that seeded sampling will diverge from `llama-server`. |
| 4 | **Edit cost.** `splice` re-decodes up to W = 1024 tail tokens: about 1 s, longer than a decode step, and every stream stalls while it runs. | Chunk the rebuild into the batch like a prefill, so other streams keep their steps. Report the cost in the verb's reply. |
| 5 | **Head-of-line blocking.** A 100k append would hold the batch for about 90 s. | Decode first, with chunked prefill (section 8.4). Cap the prefill share per step (default: whatever is left of `n_batch` after the decode tokens). |
| 6 | **Implant sync cost.** An armed hook syncs tensors and slows its ubatch. A non-null `cb_eval` alone, even disarmed, costs per-node callbacks and CUDA graph reuse. | Set `cb_eval = nullptr` whenever no implant is active, and split the batch (section 8.4). Measure in P3 and drop the split if the cost is small. |
| 7 | **`n_seq_max` is fixed at context creation.** | Start at 8. Measure 12 and 16 in P1. Raising it needs an engine restart, which the block log survives. **(operator)** Pick the default after P1's numbers. |
| 8 | **An engine crash loses KV.** | The block log rebuilds sessions (section 8.7). Optionally swap idle sessions to NVMe in the background, so a crash costs a swap-in rather than a prefill. |
| 9 | **Loopback auth.** Any local process can reach `8194` and `8195`. | `8194` requires the bearer token at `hello`. `8195` requires a per-launch secret the front passes to the engine on stdin. Bind both to `127.0.0.1` only. A non-loopback bind is opt-in. |
| 10 | **Batch numerics.** Batched logits differ in the last bits, and an autoregressive run cascades after one flip. | Gate parity single-stream. Gate batched runs on **teacher-forced single-step top-1** agreement of 99% or more (section 8.4), not on free-running agreement. Measured on stock `FA_ON` plus q4_0: 98.03% (48 of 2432 differ, `B=1` against `B=6`; `B=8` max abs diff 0.851), from the MMQ few-token, MMVQ MoE, MMVF and flash-attention kernels. An opt-in patch, `0003-batch-kernel-parity-optin.patch` (`GGML_CUDA_DISABLE_MMQ_FEW`, `GGML_CUDA_FORCE_MMVQ_MOE`, `GGML_CUDA_MMVF_UP_TO_8`), makes `B=2` equal `B=4` and `B=6` equal `B=8` bit-exactly, halves `B=8` drift, and raises `B=4` throughput about 18% and `B=6` about 4.3%. `DISABLE_MMQ_FEW` alone halves `B=8` drift with no change at `B=1`. **Recommend `DISABLE_MMQ_FEW` as the engine default, for review.** P1's verifier also batches 2 independent prompts against solo runs, to confirm no cross-sequence leak under `--kv-unified` (an earlier multi-seq `B=2` diagnostic saw a step-0 diff of 3.0). |
| 11 | **Budget full.** | Stop with `budget_full` and let the client decide (section 8.6). The OpenAI shim reports `finish_reason: length`. |
| 12 | **`hive_swap_kv` changes format.** The JSON snapshot becomes a binary `.ikv` plus a sidecar. | Bump the snapshot schema to `hive-kv/v2`. Read v1 in deterministic mode only. No caller outside the repo is known. |
| 13 | **stdio MCP.** Some MCP clients spawn the server over stdio. | The stdio entry point forwards to the running `8193` front instead of starting an engine, so there is never a second model load. |
| 14 | **Front and engine as separate processes.** It is one more moving part. | Keep them separate (section 2.2): a front restart keeps the KV. **(operator)** Confirm. |
| 15 | **Port choice.** | `8193`/`8194`/`8195`, leaving `8191` to the deterministic MCP and the relay `llama-server`s. **(operator)** Confirm. |
| 16 | **Which ACP agent, and when.** | Build no ACP face until an editor use case exists (section 7.3). **(operator)** Decide whether Palimpsest or a hive orchestrator becomes the first ACP agent. |
| 17 | **Blocks across clones.** A `splice` on a scene's shared block does not reach its clones, since each clone owns its cells after the copy. | Document it. Palimpsest edits the shared world before it clones, or splices each view. P4's board is the shared channel for live updates. |

## 12. Decisions for the operator

1. **Skip H1** (section 10), with the passthrough fallback only if phase 1 slips past about two weeks.
2. **Two processes**, the C++ engine and the Python front, so a front restart keeps the KV (risk 14).
3. **The ports** `8193` HTTP, `8194` native and `8195` engine (risk 15).
4. **The default `n_seq_max`**, decided after P1 measures 8, 12 and 16 (risk 7).
5. **The ACP agent**, if and when one is built (risk 16).
6. **Phase 1 as the demo gate**: Palimpsest's per-character scene on resident KV.

## 13. Review log

A second read of this design raised seven findings. Each is answered as follows.

| # | Finding | How the doc answers it |
|---|---|---|
| 1 | Swap save mid-generation could race the recurrent tail. | The D2H copy is synchronous at the boundary, before the next `llama_decode`; only the NVMe write is on the I/O thread (section 8.3, `kv.swap` save). |
| 2 | `clone` at `atBlock` before the cursor pairs KV `[0, cut)` with the shortconv tail from `n`, since `seq_cp` ignores `p0` and `p1`. | Chosen: reject while generating; when idle, full clone then `rebuild_suffix` on the destination. Reason: a mid-generation rebuild stalls the batch and Palimpsest forks at the cursor. Sections 3.2, 8.3; Palimpsest's per-character fork (section 4) uses the full-cursor clone. P6 limit on partial rollback with a shared cloned cell is in section 9. |
| 3 | A permanent `cb_eval` breaks CUDA graph reuse and syncs per split; `ImplantEngine::batch` assumes one ubatch. | `cb_eval` is `nullptr` unless an implant is active (sections 1, 2.1, 2.3, 8.3, 8.4, risk 6); P3 handles multi-ubatch. |
| 4 | Decode and prefill cannot share a ubatch. | Two `llama_decode` calls per tick: decode batch, then one 128-256 prefill chunk (section 8.4). |
| 5 | The CUDA graph key collides across shapes. | 3-line key patch `(nodes[0], n_nodes, n_tokens)` tracked in P1 (sections 8.4, 9). |
| 6 | Risk 10 needs a precise gate and `--kv-unified` leak check. | Teacher-forced single-step top-1, the measured 98.03%, the `0003` opt-in patch, `DISABLE_MMQ_FEW` recommended as default, and a 2-prompt batched-against-solo check in P1 (risk 10, section 9). |
| 7 | P1 VRAM. | The table gives the breakdown, about 18.5-19.0 GiB; `--cold-moe-layers` stays configurable (section 9). |
