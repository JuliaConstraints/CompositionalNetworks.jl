module FrequencyCases

using CompositionalNetworks
function select!(network, operations)
    fill!(network.weights.parent, false)
    offset = 0
    for (layer, op) in zip(network.layers, operations)
        names = collect(keys(layer.fn))
        network.weights.parent[offset + only(findall(==(op), names))] = true
        offset += length(layer.fn)
    end
    return incremental_composition(network)
end
function setups()
    x = collect(1:64)
    excess = select!(ICN(), (:count_equal_left, :sum, :count_positive, :id))
    comparison = (:count_equal_right, :sum, :count_zero, :condition_residual)
    params = (; op = (==), val = 64)
    net = ICN(; parameters = [:op, :val], parameter_values = params)
    distinct = select!(net, comparison)
    layers = [SimpleFilter, Transformation, Arithmetic, Aggregation, Comparison]
    filtered_params = (; vals = [0], params...)
    net = ICN(; parameters = [:vals, :op, :val], parameter_values = filtered_params,
        layers, connection = UInt32.(eachindex(layers)))
    filtered = select!(net, (:filter_ne_vals, comparison...))
    return (incremental_state(excess, x), incremental_state(distinct, x; params...),
        incremental_state(filtered, x; filtered_params...))
end

function single(s)
    total = 0.0
    for k in 2:10001
        total += incremental_candidate_value!(
            s, ((position = 1, old_value = 1, new_value = k),))
    end
    return total
end

function double(s)
    total = 0.0
    for k in 65:10064
        changes = ((position = 1, old_value = 1, new_value = k),
            (position = 2, old_value = 2, new_value = k))
        total += incremental_candidate_value!(s, changes)
    end
    return total
end

function update(s)
    total = 0.0
    for k in 2:10001
        total += incremental_update!(s, 1, k)
        total += incremental_update!(s, 1, 1)
    end
    return total
end

function make_case(params)
    operation = getproperty(@__MODULE__, Symbol(params["operation"]))
    family = params["family"]
    expected = operation === double ? 10000.0 : 63.0
    prepare() = setups()[family]
    function verify(state, result)
        return result == expected && iszero(incremental_value(state)) &&
               state.values == 1:64 && state.workspace.counts == Dict(i => 1 for i in 1:64)
    end
    return (; prepare, operation, verify)
end

end
