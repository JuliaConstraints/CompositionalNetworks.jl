# CompositionalNetworks.jl

An interpretable compositional network (ICN) combines named operations
to evaluate a vector. A simple network transforms the entries, combines
the transformed columns, aggregates the result and compares it to a target.
It can score an assignment independently of the search algorithm.

Install the package from a registry containing the required version with
`add CompositionalNetworks` in Julia's package mode.

## Count repeated values

Suppose four tasks use numbered slots. We want to count how many tasks
would have to move to give each task a distinct slot. Counting entries
that have an equal value to their left gives exactly this number.

For a reproducible example, select one operation in each layer of the
default network. These choices would normally come from a fitted network.
We look up the operation names to avoid relying on hard-coded weight indices.

```@example network
using CompositionalNetworks

function duplicate_network()
    net = ICN()
    fill!(net.weights.parent, false)
    offset = 0
    selected = (:count_equal_left, :sum, :count_positive, :id)
    for (layer, op) in zip(net.layers, selected)
        names = collect(keys(layer.fn))
        net.weights.parent[offset + only(findall(==(op), names))] = true
        offset += length(names)
    end
    return net
end

net = duplicate_network()
@assert incremental_supported(net)
score = incremental_composition(net)
@assert score([1, 2, 3, 4]) == 0.0
@assert score([1, 2, 2, 2]) == 2.0
score([1, 2, 2, 4])
```

The transformation counts earlier matches for each slot. The arithmetic
layer retains the single column. The aggregation counts positive entries,
and the identity comparison returns the result. Three tasks in slot two
therefore contribute two excess occurrences.

For frequent small changes, continue to [Previewing moves](@ref).

## Reusing storage for full evaluations

When every input changes, you can reuse the storage of the compiled
function across calls. For small edits, the incremental state described
above already manages its own storage.

```@example network
compiled = composition(net)
slots = [1, 2, 2, 4]
plan = composition_workspace_requirements(compiled, length(slots))
buffer = composition_workspace(compiled, length(slots))
@assert compiled(slots; X = buffer) == 1
@assert compiled([1, 2, 3, 4]; X = buffer) == 0
plan
```

This duplicate counter reports `:none`, so the buffer is `nothing` and the
kernel ignores `X`.
A `:matrix` kernel uses `rows` by `columns` entries. An `:events` kernel
uses two event slots per input. For `:unknown`, consult the specific
kernel's preparation API. The generic allocator cannot infer its needs.

Use one buffer per simultaneous evaluation. Recheck the plan when the
input length changes. Incremental states have their own storage contracts.
A custom workspace must support the operations and layouts required by
the chosen state. Subtyping `AbstractIncrementalWorkspace` alone does not
supply these methods.
