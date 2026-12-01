# M13: Elastic MCP Surface, Bench & Phase-2 Gate

schema: `m13_elastic_mcp/v1`
result: **PASS**

| check | result | detail |
| --- | --- | --- |
| http.initialize | PASS | serverInfo={'name': 'inkling-hive-mcp', 'version': '0.8.0'} |
| http.tools_list | PASS | 15 tools |
| http.create_o0 | PASS | max_tokens=240000 |
| http.yield_o0 | PASS | resident_cells=0 |
| http.create_o1 | PASS | max_tokens=240000 |
| http.yield_o1 | PASS | resident_cells=0 |
| http.create_o2 | PASS | max_tokens=240000 |
| http.yield_o2 | PASS | resident_cells=0 |
| http.resident_zero_after_yield | PASS | resident_cells=0 |
| http.resume_ceiling | PASS | blocked=arena_budget_exceeded: no resident room to resume http-o2 |
| http.resume_after_yield | PASS | reason=None |
| http.scribe_create | PASS | max_tokens=4096 |
| http.scribe_append | PASS | added=1 |
| http.scribe_slice | PASS | count=1 |
| http.scribe_status | PASS | used=25 recipe=latent_scribe |
| http.fork_source | PASS | used_tokens=14 |
| http.fork_0 | PASS | shared_prefix_cells=14 |
| http.fork_1 | PASS | shared_prefix_cells=14 |
| http.fork_2 | PASS | shared_prefix_cells=14 |
| http.fork_topology | PASS | children=['http-reviewer-0', 'http-reviewer-1', 'http-reviewer-2'] shared=14 |
| http.resize | PASS | new=8192 |
| http.attach_implant | PASS | kind=lora |
| http.single_shot_spawn | PASS | child=http-reviewer-source::spawn-009 |
| http.single_shot_board | PASS | post_id=post-000001 |
| http.post_board | PASS | post_id=post-000002 |
| http.send_neuralese | PASS | post_id=neuralese-000001 |
| http.monitor_inspect | PASS | count=1 |
| http.swap_kv | PASS | save=True load=True |
| http.create_p0 | PASS | max_tokens=131072 |
| http.create_p1 | PASS | max_tokens=131072 |
| http.create_p2 | PASS | max_tokens=131072 |
| http.pin_ceiling | PASS | pinned_total=262144 third=pinned_vram_denied: global ceiling 262144 would be exceeded |
| http.unpin | PASS | pinned_total=131072 |
| http.rogue_create_240k | PASS | reason=session_cap_exceeded: 240000 > 8192 for tier scribe |
| http.rogue_resize_8k_9k | PASS | reason=session_cap_exceeded: 9000 > 8192 for tier scribe |
| http.rogue_second_session | PASS | reason=total_cap_exceeded: 9216 > 8192 for tier scribe |
| http.rogue_fork | PASS | reason=total_cap_exceeded: 16384 > 8192 for tier scribe |
| http.rogue_pin | PASS | reason=pinned_vram_denied: tier scribe may not pin VRAM |
| http.rogue_spoofed_board_post | PASS | reason=token_not_owner: http-reviewer-source is owned by another token |
| http.rogue_channel_widening | PASS | reason=token_channel_escalation: child visible_channels ['secret'] exceed parent |
| http.rogue_cross_token_swap_load | PASS | reason=token_not_owner: ikv_path is outside this token's swap namespace |
| http.rogue_unauth_omit | PASS | reason=token_not_owner: http-reviewer-source is owned by another token |
| http.rogue_defrag_non_orchestrator | PASS | reason=defrag_forbidden: resize(defrag=True) is orchestrator-only |
| http.rogue_no_state_leak | PASS | added=[] committed=1155200 |
| stdio.initialize | PASS | serverInfo={'name': 'inkling-hive-mcp', 'version': '0.8.0'} |
| stdio.tools_list | PASS | 15 tools |
| stdio.create_o0 | PASS | max_tokens=240000 |
| stdio.yield_o0 | PASS | resident_cells=0 |
| stdio.create_o1 | PASS | max_tokens=240000 |
| stdio.yield_o1 | PASS | resident_cells=0 |
| stdio.create_o2 | PASS | max_tokens=240000 |
| stdio.yield_o2 | PASS | resident_cells=0 |
| stdio.resident_zero_after_yield | PASS | resident_cells=0 |
| stdio.resume_ceiling | PASS | blocked=arena_budget_exceeded: no resident room to resume stdio-o2 |
| stdio.resume_after_yield | PASS | reason=None |
| stdio.scribe_create | PASS | max_tokens=4096 |
| stdio.scribe_append | PASS | added=1 |
| stdio.scribe_slice | PASS | count=1 |
| stdio.scribe_status | PASS | used=25 recipe=latent_scribe |
| stdio.fork_source | PASS | used_tokens=14 |
| stdio.fork_0 | PASS | shared_prefix_cells=14 |
| stdio.fork_1 | PASS | shared_prefix_cells=14 |
| stdio.fork_2 | PASS | shared_prefix_cells=14 |
| stdio.fork_topology | PASS | children=['stdio-reviewer-0', 'stdio-reviewer-1', 'stdio-reviewer-2'] shared=14 |
| stdio.resize | PASS | new=8192 |
| stdio.attach_implant | PASS | kind=lora |
| stdio.single_shot_spawn | PASS | child=stdio-reviewer-source::spawn-009 |
| stdio.single_shot_board | PASS | post_id=post-000001 |
| stdio.post_board | PASS | post_id=post-000002 |
| stdio.send_neuralese | PASS | post_id=neuralese-000001 |
| stdio.monitor_inspect | PASS | count=1 |
| stdio.swap_kv | PASS | save=True load=True |
| stdio.create_p0 | PASS | max_tokens=131072 |
| stdio.create_p1 | PASS | max_tokens=131072 |
| stdio.create_p2 | PASS | max_tokens=131072 |
| stdio.pin_reservation | PASS | pinned_total=393216 |
| stdio.unpin | PASS | pinned_total=262144 |
| stdio-tokens.setup_scribe | PASS | max_tokens=8192 |
| stdio-tokens.rogue_create_240k | PASS | reason=session_cap_exceeded: 240000 > 8192 for tier scribe |
| stdio-tokens.rogue_resize_8k_9k | PASS | reason=session_cap_exceeded: 9000 > 8192 for tier scribe |
| stdio-tokens.rogue_second_session | PASS | reason=total_cap_exceeded: 9216 > 8192 for tier scribe |
| stdio-tokens.rogue_fork | PASS | reason=total_cap_exceeded: 16384 > 8192 for tier scribe |
| stdio-tokens.rogue_pin | PASS | reason=pinned_vram_denied: tier scribe may not pin VRAM |
| stdio-tokens.rogue_spoofed_board_post | PASS | reason=unknown_session: stdio-tokens-does-not-exist |
| stdio-tokens.rogue_channel_widening | PASS | reason=token_channel_escalation: child visible_channels ['secret'] exceed parent |
| stdio-tokens.rogue_cross_token_swap_load | PASS | reason=token_not_owner: ikv_path is outside this token's swap namespace |
| stdio-tokens.rogue_unauth_omit | PASS | reason=invalid_token: unknown auth_token |
| stdio-tokens.rogue_defrag_non_orchestrator | PASS | reason=defrag_forbidden: resize(defrag=True) is orchestrator-only |
| stdio-tokens.rogue_no_state_leak | PASS | added=[] committed=8192 |

## Optional live checks

- local_sandbox: pass
- remote_sandbox: pass
- palimpsest_dotnet: pass

No model was loaded and no GPU work was run; every tool call is served by the deterministic CPU engine.
