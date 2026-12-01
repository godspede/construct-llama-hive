# Phase-2 Elastic Acceptance Gate

schema: `phase2_elastic_done/v1`
result: **PASS**

| gate | status | detail |
| --- | --- | --- |
| milestone_M9 | PASS | passed=True |
| milestone_M10 | PASS | passed=True |
| milestone_M11 | PASS | passed=True |
| milestone_M12 | PASS | passed=True |
| milestone_M13 | PASS | passed=True |
| gpu_safety_M9 | PASS | peak=21852 free=2458 |
| gpu_safety_M10 | PASS | peak=None free=22893 |
| gpu_safety_M11 | PASS | peak=19191 free=5119 |
| gpu_safety_M12 | PASS | peak=17291 free=7019 |
| gpu_safety_M13 | PASS | no VRAM counters reported |
| warm_pool_tokens | PASS | m12.warm_tokens=3128192 target=3000000 |
| bench_verify_m7 | PASS | rc=0 M7 MCP PALIMPSEST: PASS |
| bench_verify_m13 | PASS | rc=0 M13 ELASTIC MCP: PASS |
| pytest_unit_suite | PASS | rc=0 <sys>:0: DeprecationWarning: builtin type swigvarlink has no __module__ attribute |
| notebook_milestones | PASS | missing=[] url=True |
| report_artifact | PASS | bytes=66848 external_assets=0 fifteen_tools=True hive_arena_status=True |
| oss_hygiene | PASS | tracked_files=169 clean |
