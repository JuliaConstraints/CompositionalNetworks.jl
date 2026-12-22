# Incremental API

## Construct and reuse a state

```@docs
CompositionalNetworks.AbstractICN
CompositionalNetworks.AbstractIncrementalComposition
CompositionalNetworks.incremental_composition
CompositionalNetworks.incremental_state
CompositionalNetworks.incremental_candidate_value!
```

## Operation guide

| Call | Purpose |
|:-----|:--------|
| `incremental_supported(network)` | Check whether the current operations support an incremental evaluator. |
| `incremental_workspace(score, values)` | Allocate compatible storage separately when required. |
| `incremental_value(state)` | Read the current score. |
| `incremental_update!(state, position, value)` | Commit a replacement and return the updated score. |
| `incremental_rebuild!(state, values)` | Recompute state and score from a full assignment. |

Pass network-specific parameters to the state constructor. Workspace
requirements vary across composition families.

# Persistent composition records

```@docs
CompositionalNetworks.composition_record
CompositionalNetworks.restore_composition
```

`composition_record` accepts a `Composition` retaining a standard `ICN` built
from the package's unmodified layer catalogues and uses a package-generated
callable. It returns only strings, Booleans, integers, finite floats, arrays and
string-keyed dictionaries. The `format` and `version` fields identify the
grammar (`CompositionalNetworks.ICN`, version `1`). Each layer records its name
and selected operations; `weights` contains the complete Boolean catalogues,
while `weight_indices` and `weight_lengths` preserve the compact view, including
parameter-filtered catalogues. `parameters`, `connection` and tagged `constants`
complete the snapshot.
The input must be the unmodified snapshot returned by `composition(::ICN)`;
manually assembled wrappers are outside the persistence contract.

The record can be written and read with the TOML standard library without adding
a package dependency:

```julia
using TOML
record = composition_record(compiled)
text = sprint(io -> TOML.print(io, record))
restored = restore_composition(TOML.parse(text))
```

Restore resolves layer and operation names only in the fixed built-in
catalogues. It does not evaluate record text as Julia code or deserialize
closures, tasks, workspaces, caches or other opaque objects. Unknown fields,
versions, layers, operations, inconsistent weights or parameters, and malformed
constants throw `ArgumentError`.

Constants support tagged `Bool`, `Int32`, `Int64`, finite `Float64`, `String`, `Symbol`
and `Nothing` values, plus tuples, named tuples, vectors and dictionaries whose
declared key/element types are those scalar types or `Any`. Functions, ranges,
other numeric/container types and non-finite floats are refused rather than
converted lossily. Runtime keyword values are not captured: callers supply
parameters such as operators, targets and language objects again when calling
the restored composition. The render cache is empty and the workspace is
recomputed by the normal compiler.

The lazy reduction APIs use the same penalty terminology:
`reduce_icn_outputs(penalty_function, values, reduction)` and
`icn_zero_set(penalty_function, values, reduction)`.
