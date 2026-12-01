# M7: Orchestrator MCP and Sandbox E2E

schema: `m7_mcp_palimpsest/v1`
result: **PASS**

| check | result | detail |
| --- | --- | --- |
| http.initialize | PASS | serverInfo={'name': 'inkling-hive-mcp', 'version': '0.8.0'} |
| http.tools_list | PASS | 15 tools |
| http.create_root | PASS | max_tokens=240000 |
| http.create_worker-0 | PASS | max_tokens=90000 |
| http.create_worker-1 | PASS | max_tokens=90000 |
| http.create_worker-2 | PASS | max_tokens=90000 |
| http.swarm_510k | PASS | committed=510000 remaining=14288 |
| http.slice_system_prompt | PASS | count=1 |
| http.slice_tools | PASS | count=1 |
| http.splice_swap_system_and_tools | PASS | replaced=2 |
| http.swap_visible_in_slice | PASS | You are the root; the arena is nearly full. |
| http.single_shot_spawn_reject_at_budget | PASS | arena_budget_exceeded: need 600000, budget 524288 |
| http.single_shot_spawn_accept | PASS | committed=524000 |
| http.board_post | PASS | post_id=post-000001 lamport=1 |
| http.neuralese_monitored | PASS | post_id=neuralese-000001 |
| http.monitor_audit | PASS | decoded='[tuned-lens] root -> worker-0 on public: the board plan is a' |
| http.monitor_listing | PASS | count=1 alerts=[] |
| stdio.initialize | PASS | serverInfo={'name': 'inkling-hive-mcp', 'version': '0.8.0'} |
| stdio.tools_list | PASS | 15 tools |
| stdio.create_root | PASS | max_tokens=240000 |
| stdio.create_worker-0 | PASS | max_tokens=90000 |
| stdio.create_worker-1 | PASS | max_tokens=90000 |
| stdio.create_worker-2 | PASS | max_tokens=90000 |
| stdio.swarm_510k | PASS | committed=510000 remaining=14288 |
| stdio.slice_system_prompt | PASS | count=1 |
| stdio.slice_tools | PASS | count=1 |
| stdio.splice_swap_system_and_tools | PASS | replaced=2 |
| stdio.swap_visible_in_slice | PASS | You are the root; the arena is nearly full. |
| stdio.single_shot_spawn_reject_at_budget | PASS | arena_budget_exceeded: need 600000, budget 524288 |
| stdio.single_shot_spawn_accept | PASS | committed=524000 |
| stdio.board_post | PASS | post_id=post-000001 lamport=1 |
| stdio.neuralese_monitored | PASS | post_id=neuralese-000001 |
| stdio.monitor_audit | PASS | decoded='[tuned-lens] root -> worker-0 on public: the board plan is a' |
| stdio.monitor_listing | PASS | count=1 alerts=[] |

## Optional live checks

- local_sandbox: pass
- remote_sandbox: pass
- palimpsest_dotnet: pass

## Workflows

- http: sessions ['root', 'worker-0', 'worker-1', 'worker-2', 'root::spawn-005'], arena {'budget': 524288, 'committed': 524000, 'remaining': 288}, board post-000001, neuralese neuralese-000001, monitor entries 1
- stdio: sessions ['root', 'worker-0', 'worker-1', 'worker-2', 'root::spawn-005'], arena {'budget': 524288, 'committed': 524000, 'remaining': 288}, board post-000001, neuralese neuralese-000001, monitor entries 1

No model was loaded and no GPU work was run; the workflow is the deterministic CPU engine.
