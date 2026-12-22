# A concrete callable whose normalized pair program is a type parameter.  The
# generated call method below turns that program into scalar loops, so evaluating
# it needs neither the interpreter's result dictionary nor intermediate arrays.
struct _PreparedPrimitive{P, R} <: Function
    relation::R
end

const _PREPARED_PAIR_OPERATIONS = (
    :all_index_pairs, :adjacent_index_pairs, :aligned_index_pairs
)

function _prepared_empty_input(reference)
    reference isa InputReference && isempty(reference.indices)
end

function _prepared_node(nodes, name)
    for node in nodes
        node[1] === name && return node
    end
    return nothing
end

function _prepared_topology_valid(nodes)
    isempty(nodes) && return false
    seen = Set{Symbol}()
    for node in nodes
        name = node[1]
        name isa Symbol && !(name in seen) || return false
        for operand in node[3]
            if operand isa Symbol
                operand in seen || return false
            elseif operand isa ParameterReference
                return false
            end
        end
        push!(seen, name)
    end
    return nodes[end][1] === :result
end

# Collect only the nodes needed by the result.  This is preparation/compile-time
# bookkeeping; no part of this structure is retained by the generated callable.
function _prepared_collect_required!(required, nodes, reference)
    _prepared_empty_input(reference) && return true
    reference isa Symbol || return false
    reference in required && return true
    node = _prepared_node(nodes, reference)
    isnothing(node) && return false
    push!(required, reference)
    operation = node[2]
    operands = node[3]
    if operation in _PREPARED_PAIR_OPERATIONS
        return length(operands) == 1 && _prepared_empty_input(operands[1])
    elseif operation in (:first_indices, :second_indices)
        return length(operands) == 1 && operands[1] isa Symbol &&
               _prepared_collect_required!(required, nodes, operands[1])
    elseif operation === :gather
        return length(operands) == 3 && _prepared_empty_input(operands[1]) &&
               operands[2] isa Symbol && _prepared_empty_input(operands[3]) &&
               _prepared_collect_required!(required, nodes, operands[2])
    elseif operation === :compare
        return length(operands) == 3 && operands[3] isa Function &&
               _prepared_collect_required!(required, nodes, operands[1]) &&
               _prepared_collect_required!(required, nodes, operands[2])
    elseif operation === :reduce_boolean_score
        return length(operands) == 2 &&
               (operands[2] isa Val{:all} || operands[2] isa Val{:any}) &&
               _prepared_collect_required!(required, nodes, operands[1])
    end
    return false
end

# Return (domain, index-kind) for a scalar value in a comparison.  Domains retain
# the producing pair node until compatibility has been checked; the generated
# loop needs only the operation and the index kind afterwards.
function _prepared_value_descriptor(nodes, reference)
    if _prepared_empty_input(reference)
        return ((:positions, :eachindex), :position)
    end
    reference isa Symbol || return nothing
    gather = _prepared_node(nodes, reference)
    (!isnothing(gather) && gather[2] === :gather) || return nothing
    operands = gather[3]
    length(operands) == 3 && _prepared_empty_input(operands[1]) &&
    _prepared_empty_input(operands[3]) || return nothing
    indices = _prepared_node(nodes, operands[2])
    isnothing(indices) && return nothing
    if indices[2] in (:first_indices, :second_indices)
        length(indices[3]) == 1 && indices[3][1] isa Symbol || return nothing
        pair = _prepared_node(nodes, indices[3][1])
        isnothing(pair) && return nothing
        pair[2] in _PREPARED_PAIR_OPERATIONS || return nothing
        length(pair[3]) == 1 && _prepared_empty_input(pair[3][1]) || return nothing
        kind = indices[2] === :first_indices ? :first : :second
        return ((:pairs, pair[1], pair[2]), kind)
    end
    return nothing
end

function _prepared_plan(nodes)
    _prepared_topology_valid(nodes) || return nothing
    result = nodes[end]
    result[2] === :reduce_boolean_score || return nothing
    required = Set{Symbol}()
    _prepared_collect_required!(required, nodes, :result) || return nothing
    # Extra nodes are not fused: their eager errors and side effects would be
    # lost.  Candidate enumeration already removes such dead nodes.
    length(required) == length(nodes) || return nothing
    comparison = _prepared_node(nodes, result[3][1])
    (!isnothing(comparison) && comparison[2] === :compare) || return nothing
    left = _prepared_value_descriptor(nodes, comparison[3][1])
    right = _prepared_value_descriptor(nodes, comparison[3][2])
    left === nothing && return nothing
    right === nothing && return nothing
    left[1] == right[1] || return nothing
    domain = left[1]
    if domain[1] === :positions
        left[2] === :position && right[2] === :position || return nothing
    else
        left[2] in (:first, :second) && right[2] in (:first, :second) ||
            return nothing
    end
    reducer = result[3][2] isa Val{:all} ? :all : :any
    checks = Tuple[]
    for node in nodes
        if node[2] in _PREPARED_PAIR_OPERATIONS
            push!(checks, (:pair, node[2]))
        elseif node[2] === :gather
            push!(checks, (:gather,))
        end
    end
    return ((domain, left[2], right[2], reducer, Tuple(checks)), comparison[3][3])
end

@inline _prepared_pair_check(::Val{operation},
    values::AbstractVector{<:Real}) where {operation} = Base.require_one_based_indexing(values)
@inline _prepared_pair_check(::Val{operation}, values) where {operation} = throw(MethodError(
    _primitive, (Val(operation), values)))

@inline function _prepared_gather_check(source::AbstractVector{<:Real}, assignment)
    Base.require_one_based_indexing(source)
    length(source) == length(assignment) || throw(DimensionMismatch(
        "a pair operand requires one entry per assignment value"
    ))
    return nothing
end
@inline _prepared_gather_check(source::Real, assignment) = nothing
@inline _prepared_gather_check(source, assignment) = throw(MethodError(
    _primitive, (Val(:gather), source, assignment)))

# Keep the relation call outside the reduction helper: map(compare) is eager in
# the interpreter, so every relation call must happen even when all/any could
# short-circuit its Boolean result.
@inline _prepared_reduction_step(::Val{:all}, state, value) = all((state, value))
@inline _prepared_reduction_step(::Val{:any}, state, value) = any((state, value))

function _prepared_value_ast(domain, kind, variables)
    domain[1] === :positions && return :(x[$(variables.position)])
    domain[3] === :aligned_index_pairs && return :(x[$(variables.index)])
    kind === :first && return :(x[$(variables.left)])
    return :(x[$(variables.right)])
end

function _prepared_ast(plan)
    domain, left_kind, right_kind, reducer, checks = plan
    prologue = Expr(:block)
    for check in checks
        if check[1] === :pair
            push!(prologue.args, Expr(:call, :_prepared_pair_check, Val(check[2]), :x))
        else
            push!(prologue.args, :(_prepared_gather_check(x, x)))
        end
    end

    aligned = domain[1] === :pairs && domain[3] === :aligned_index_pairs
    adjacent = domain[1] === :pairs && domain[3] === :adjacent_index_pairs
    variables = (
        position = :prepared_position,
        left = aligned ? :prepared_aligned : :prepared_left,
        right = aligned ? :prepared_aligned :
                (adjacent ? :(prepared_left + 1) : :prepared_right),
        index = :prepared_aligned
    )
    left_value = _prepared_value_ast(domain, left_kind, variables)
    right_value = _prepared_value_ast(domain, right_kind, variables)
    relation_call = Expr(:call, :(prepared.relation), left_value, right_value)
    step = Expr(:(=), :prepared_state,
        Expr(:call, :_prepared_reduction_step, Val(reducer),
            :prepared_state, relation_call))
    body = Expr(:block, step)

    loop = if domain[1] === :positions
        Expr(:for, Expr(:(=), :prepared_position, :(eachindex(x))), body)
    elseif domain[3] === :all_index_pairs
        inner = Expr(:for,
            Expr(:(=), :prepared_right, :((prepared_left + 1):length(x))), body)
        Expr(:for, Expr(:(=), :prepared_left, :(1:(length(x) - 1))), inner)
    elseif adjacent
        Expr(:for, Expr(:(=), :prepared_left, :(1:(length(x) - 1))), body)
    else
        Expr(:for, Expr(:(=), :prepared_aligned, :(axes(x, 1))), body)
    end
    initial = Expr(:(=), :prepared_state, reducer === :all)
    return Expr(:block, prologue, initial, loop, :(return Int(!prepared_state)))
end

@generated function (prepared::_PreparedPrimitive{P, R})(x; parameters...) where {P, R}
    return _prepared_ast(P)
end

prepare_primitive(decoded::DecodedPrimitiveICN) = decoded

"""
    prepare_primitive(decoded::DecodedPrimitiveICN{:wired_graph})

Return a concrete callable prepared for the closed, input-only compare/reduce
graphs produced by `primitive_wiring_candidates` for the learned pair-composition
family.  Supported graphs contain one `compare` and a final
`reduce_boolean_score`, with optional pair/index producers and input gathers;
direct input comparisons are included.  Pair order, operand order, and reduction
are encoded in the callable type, and the relation is held in a concretely typed
field.

After preparation and warmup, evaluation uses direct scalar loops and allocates no result
dictionary, pair/index/gather/comparison array, or other intermediate array.
The relation is evaluated for every element before the Boolean reduction, as in
the interpreter's eager `map`.  Unsupported graphs, including graphs with
runtime parameter or constant bindings, return `decoded` unchanged.
"""
function prepare_primitive(decoded::DecodedPrimitiveICN{:wired_graph})
    isempty(decoded.constants) || return decoded
    nodes = Tuple((node.name, node.operation, node.operands) for node in decoded.ir.nodes)
    prepared = _prepared_plan(nodes)
    isnothing(prepared) && return decoded
    plan, relation = prepared
    relation_type = typeof(relation)
    try
        return _PreparedPrimitive{plan, relation_type}(relation)
    catch error
        error isa TypeError || error isa ArgumentError || error isa ErrorException ||
            rethrow()
        return decoded
    end
end
