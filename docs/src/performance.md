# Memory and performance

## Choosing a lifecycle

For one evaluation, call the compiled composition on the input vector.
For repeated changes, construct an incremental state once. Keep it across
previews and accepted updates. Each state needs exclusive access to its
mutable storage. Use a separate state for each concurrent search.

For advanced use, `workspace = incremental_workspace(score, values)` creates
the default buffers separately. Pass them to
`incremental_state(score, values; workspace)`. The state retains them.
Parameter arrays can also be retained by reference. Rebuild if their
contents change in a way that invalidates cached values.

## Frequency tables

The duplicate-count, distinct-count and filtered distinct-count families
can preview one or two replacements by consulting existing key frequencies.
A second replacement accounts for the first one's effect on both keys.
The preview does not insert speculative keys. Filtered states apply their
value-local predicate before counting a key.

The integer workloads in this package target zero bytes for warmed previews.
A batch with more than two changes or values requiring conversion uses
temporary updates and restoration. Real updates can still allocate when
new keys force a dictionary rehash. Custom predicates, comparisons and
value types can also allocate. Performance of other composition families
depends on the selected operations.

## Reproduce the checks

From the checkout, run the frequency scenarios in an isolated environment.

```sh
julia --project=perf -e 'using Pkg; Pkg.instantiate()'
julia --project=perf -e 'using PerfChecker; c = load_scenario_catalog("perf/scenarios.toml"); r = run_scenarios(c; project="perf", samples=3, threads=1); @assert all(bundle_passed, r)'
```

Each scenario prepares a state from 64 distinct integers. It then scores
10,000 single or paired proposals or applies and undoes 10,000 updates.
Verification checks the accumulated score, assignment and frequency table
after the workload. BenchmarkTools, Chairmarks and allocation profiling
run as separate collectors.
