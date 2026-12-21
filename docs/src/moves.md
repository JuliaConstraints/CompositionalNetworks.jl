# Previewing moves

This example uses the duplicate-count network from [CompositionalNetworks.jl](@ref).
The state stores a copy of the input and prepares its own frequency table.

```@example moves
using CompositionalNetworks

function duplicate_score()
    net = ICN()
    fill!(net.weights.parent, false)
    offset = 0
    for (layer, op) in zip(net.layers, (:count_equal_left, :sum, :count_positive, :id))
        names = collect(keys(layer.fn))
        net.weights.parent[offset + only(findall(==(op), names))] = true
        offset += length(names)
    end
    return incremental_composition(net)
end

score = duplicate_score()
slots = [1, 2, 2, 4]
state = incremental_state(score, slots)
@assert incremental_value(state) == 1.0
move = (position = 3, old_value = 2, new_value = 3)
@assert incremental_candidate_value!(state, (move,)) == 0.0
incremental_value(state)
```

A preview leaves the committed score at one. Use a one-element tuple
for a single move. To accept the proposal, update the state directly.

```@example moves
@assert incremental_update!(state, move.position, move.new_value) == 0.0
@assert slots == [1, 2, 2, 4]
incremental_value(state)
```

## Ordered changes

Use positions local to the assignment. Supply the actual old value just
before each change. In particular, if a position is changed twice the
second move starts from the first move's new value.

```@example moves
changes = ((position = 1, old_value = 1, new_value = 5),
           (position = 1, old_value = 5, new_value = 4))
@assert incremental_candidate_value!(state, changes) == score([4, 2, 3, 4])
@assert incremental_value(state) == 0.0
incremental_rebuild!(state, slots)
```

A rebuild replaces the entire assignment while reusing the state. For
this network its length must stay fixed. Create another state for a
different number of tasks.
