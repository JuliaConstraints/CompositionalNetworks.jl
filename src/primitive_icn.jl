"One selected primitive with ordered references to its operands."
struct CompositionPrimitive
    name::Symbol
    operation::Symbol
    operands::Tuple
end

"""
Selected primitive expression in evaluation order. A symbol operand references an
earlier node. Input and keyword operands use the ordinary composition references.
"""
struct PrimitiveCompositionIR{Kind}
    nodes::Vector{CompositionPrimitive}
    parameters::Vector{Symbol}
end

struct PrimitivePort
    category::Symbol
    axes::Tuple
end
function Base.:(==)(left::PrimitivePort, right::PrimitivePort)
    left.category === right.category && left.axes == right.axes
end

const _INPUT_PORT = PrimitivePort(:numeric, (:positions,))
const _SCALAR_PORT = PrimitivePort(:numeric, ())

function _require_primitive_port(condition::Bool, node)
    condition ||
        throw(ArgumentError("incompatible primitive operands at $(node.name) ($(node.operation))"))
end

"""
Validate the symbolic axes of an ordered primitive graph without an example assignment.
A pair axis identifies its producer, so adjacent and aligned pairs cannot be mixed
merely because their runtime arrays happen to have the same size.
"""
function _checked_primitive_ir(::Val{Kind}, nodes, names; sources = Dict()) where {Kind}
    ports = Dict{Symbol, PrimitivePort}()
    resolve(ref::Symbol) = ports[ref]
    resolve(::InputReference) = _INPUT_PORT
    resolve(ref::ParameterReference) = sources[ref]
    for node in nodes
        ports[node.name] = _primitive_port(Val(node.operation), node, resolve)
    end
    result = ports[:result]
    _require_primitive_port(
        result.category === :numeric && isempty(result.axes), last(nodes))
    return PrimitiveCompositionIR{Kind}(nodes, names)
end

function _primitive_port(::Val{Op}, node, resolve) where {Op}
    args = node.operands
    if Op in (:all_index_pairs, :adjacent_index_pairs, :aligned_index_pairs, :input_indices)
        source = resolve(args[1])
        _require_primitive_port(
            source.category === :numeric && length(source.axes) == 1, node)
        return Op === :input_indices ? PrimitivePort(:indices, source.axes) :
               PrimitivePort(:pairs, ((:pairs, node.name, only(source.axes)),))
    elseif Op in (:first_indices, :second_indices)
        port = resolve(args[1])
        _require_primitive_port(port.category === :pairs, node)
        return PrimitivePort(:indices, port.axes)
    elseif Op in (:gather, :gather_columns)
        indices = resolve(args[2])
        _require_primitive_port(
            indices.category === :indices &&
                resolve(args[3]).axes == (:positions,), node)
        axes = Op === :gather ? indices.axes : ((:rows, args[1]), indices.axes...)
        return PrimitivePort(:numeric, axes)
    elseif Op === :unit_values
        port = resolve(args[1])
        _require_primitive_port(port.category === :numeric && length(port.axes) == 1, node)
        return port
    elseif Op === :group_totals
        labels, weights = resolve(args[1]), resolve(args[2])
        _require_primitive_port(
            labels.category === :numeric && labels == weights &&
                length(labels.axes) == 1,
            node)
        return PrimitivePort(:numeric, ((:group_keys, args[3]),))
    elseif Op === :align_group_values
        totals = resolve(args[2])
        _require_primitive_port(
            totals.category === :numeric && length(totals.axes) == 1, node)
        return totals
    elseif Op === :compare_group_bounds
        totals, lower, upper = map(resolve, args)
        _require_primitive_port(
            totals == lower == upper && totals.category === :numeric &&
                length(totals.axes) == 1,
            node)
        return PrimitivePort(:boolean, totals.axes)
    elseif Op === :boolean_and
        left, right = resolve(args[1]), resolve(args[2])
        _require_primitive_port(left.category === :boolean && left == right, node)
        return left
    elseif Op === :propagate_labels
        _require_primitive_port(resolve(args[1]) == _INPUT_PORT, node)
        return PrimitivePort(:state_set, ())
    elseif Op === :intersection_count
        _require_primitive_port(resolve(args[1]).category === :state_set, node)
        return _SCALAR_PORT
    elseif Op === :first_occurrences
        _require_primitive_port(resolve(args[1]) == _INPUT_PORT, node)
        return PrimitivePort(:numeric, ((:queried_values, args[2]),))
    elseif Op === :consecutive_differences
        port = resolve(args[1])
        _require_primitive_port(port.category === :numeric && length(port.axes) == 1, node)
        return PrimitivePort(:numeric, ((:neighbors, only(port.axes)),))
    elseif Op === :position_labels
        axis = resolve(args[1])
        _require_primitive_port(axis.category === :numeric && length(axis.axes) == 1, node)
        return axis
    elseif Op === :bounded_index_vector
        values, indices = resolve(args[1]), resolve(args[2])
        _require_primitive_port(
            values.category === :numeric && length(values.axes) == 1 &&
                indices.category === :numeric && length(indices.axes) == 1,
            node)
        return PrimitivePort(:indirect_indices, (only(indices.axes), only(values.axes)))
    elseif Op in (:index_defined_mask, :trace_successors)
        indices = resolve(args[1])
        _require_primitive_port(indices.category === :indirect_indices, node)
        if Op === :trace_successors
            start = resolve(args[2])
            _require_primitive_port(
                first(indices.axes) == last(indices.axes) &&
                    start.category === :optional_index &&
                    start.axes == (first(indices.axes),),
                node)
        end
        return PrimitivePort(:boolean, (first(indices.axes),))
    elseif Op === :first_true_index
        mask = resolve(args[1])
        _require_primitive_port(mask.category === :boolean && length(mask.axes) == 1, node)
        return PrimitivePort(:optional_index, mask.axes)
    elseif Op === :at_index_vector
        values, indices = resolve(args[1]), resolve(args[2])
        _require_primitive_port(
            indices.category === :indirect_indices &&
                values.axes == (last(indices.axes),),
            node)
        return PrimitivePort(:optional_numeric, (first(indices.axes),))
    elseif Op === :defined_compare_vector
        left, right = resolve(args[1]), resolve(args[2])
        _require_primitive_port(
            left.category === :optional_numeric && right.category === :numeric &&
                left.axes == right.axes,
            node)
        return PrimitivePort(:boolean, left.axes)
    elseif Op === :comparison_indicators
        values = resolve(args[1])
        _require_primitive_port(
            values.category === :numeric && length(values.axes) == 1, node)
        return values
    elseif Op === :add_scalar_scores
        _require_primitive_port(
            all(argument -> resolve(argument) == _SCALAR_PORT, args), node)
        return _SCALAR_PORT
    elseif Op === :bounded_coordinates
        values = resolve(args[1])
        _require_primitive_port(values.category in (:numeric, :matrix_input), node)
        return PrimitivePort(:coordinates, values.axes)
    elseif Op === :at_coordinates
        values, coordinates = resolve(args[1]), resolve(args[2])
        _require_primitive_port(
            coordinates.category === :coordinates &&
                values.axes == coordinates.axes, node)
        return PrimitivePort(:optional_numeric, ())
    elseif Op === :defined_comparison_score
        _require_primitive_port(resolve(args[1]).category === :optional_numeric, node)
        return _SCALAR_PORT
    elseif Op === :transpose_grid
        grid = resolve(args[1])
        _require_primitive_port(grid.category === :numeric && length(grid.axes) == 2, node)
        return PrimitivePort(:numeric, reverse(grid.axes))
    elseif Op === :grid_column_positions
        grid = resolve(args[1])
        _require_primitive_port(grid.category === :numeric && length(grid.axes) == 2, node)
        return PrimitivePort(:numeric, (last(grid.axes),))
    elseif Op === :gather_grid_columns
        grid, indices = resolve(args[1]), resolve(args[2])
        _require_primitive_port(
            grid.category === :numeric && length(grid.axes) == 2 &&
                indices.category === :indices,
            node)
        axis = only(indices.axes)
        source_axis = axis isa Tuple && first(axis) === :pairs ? last(axis) : axis
        _require_primitive_port(last(grid.axes) == source_axis, node)
        return PrimitivePort(:numeric, (first(grid.axes), indices.axes...))
    elseif Op === :compare_order_grid
        left, right = resolve(args[1]), resolve(args[2])
        _require_primitive_port(
            left == right && left.category === :numeric && length(left.axes) == 2, node)
        return left
    elseif Op === :first_nonzero_columns
        grid = resolve(args[1])
        _require_primitive_port(grid.category === :numeric && length(grid.axes) == 2, node)
        return PrimitivePort(:numeric, (last(grid.axes),))
    elseif Op === :add_aligned_grids
        left, right = resolve(args[1]), resolve(args[2])
        _require_primitive_port(
            left == right && left.category === :numeric &&
                length(left.axes) == 2, node)
        return left
    elseif Op === :compare_grid_scalar
        grid = resolve(args[1])
        _require_primitive_port(grid.category === :numeric && length(grid.axes) == 2, node)
        return PrimitivePort(:boolean, grid.axes)
    elseif Op === :align_input_columns
        columns = resolve(args[2])
        _require_primitive_port(columns == _INPUT_PORT, node)
        return PrimitivePort(:numeric, ((:rows, args[1]), :positions))
    elseif Op === :align_boolean_grid
        grid = resolve(args[2])
        _require_primitive_port(length(grid.axes) == 2, node)
        return PrimitivePort(:boolean, grid.axes)
    elseif Op in (:boolean_or, :boolean_equal)
        left, right = resolve(args[1]), resolve(args[2])
        _require_primitive_port(left.category === :boolean && left == right, node)
        return left
    elseif Op === :pair_row
        port = resolve(args[1])
        _require_primitive_port(port.category === :numeric && length(port.axes) == 1, node)
        return PrimitivePort(:numeric, (:singleton, port.axes...))
    elseif Op in (:multiply_aligned, :add, :subtract, :compare, :compare_pair_rows,
        :add_pair_values_to_rows)
        left, right = resolve(args[1]), resolve(args[2])
        rank = Op in (:compare_pair_rows, :add_pair_values_to_rows) ? 2 : 1
        _require_primitive_port(
            left.category === :numeric && right.category === :numeric &&
                length(left.axes) == rank,
            node)
        expected = if Op === :compare_pair_rows && length(right.axes) == 2 &&
                      first(right.axes) === :singleton
            (:singleton, last(left.axes))
        elseif Op === :add_pair_values_to_rows
            (last(left.axes),)
        else
            left.axes
        end
        _require_primitive_port(right.axes == expected, node)
        return PrimitivePort(Op in (:compare, :compare_pair_rows) ? :boolean : :numeric,
            left.axes)
    elseif Op === :window_indices
        _require_primitive_port(resolve(args[1]).axes == (:positions,), node)
        return PrimitivePort(:scopes, ((:windows, node.name),))
    elseif Op in (:window_totals, :window_scores)
        values, scopes = resolve(args[1]), resolve(args[2])
        _require_primitive_port(
            values.category === :numeric && values.axes == (:positions,) &&
                scopes.category === :scopes,
            node)
        return PrimitivePort(:numeric, scopes.axes)
    elseif Op === :compare_scalar
        values = resolve(args[1])
        _require_primitive_port(
            values.category === :numeric && length(values.axes) == 1, node)
        if args[2] isa Symbol
            target = resolve(args[2])
            _require_primitive_port(
                target.category === :numeric && isempty(target.axes), node)
        end
        return PrimitivePort(:boolean, values.axes)
    elseif Op === :compare_cross_rows
        left, right = resolve(args[1]), resolve(args[2])
        _require_primitive_port(
            left.category === :numeric && right.category === :numeric &&
                length(left.axes) == 2 && length(right.axes) == 2 &&
                last(left.axes) == last(right.axes),
            node)
        return PrimitivePort(:boolean,
            ((:cross_rows, first(left.axes), first(right.axes)), last(left.axes)))
    elseif Op in (:absolute_values, :distinct_values, :select_membership)
        port = resolve(args[1])
        _require_primitive_port(port.category === :numeric && length(port.axes) == 1, node)
        if Op === :select_membership
            collection = resolve(args[2])
            _require_primitive_port(
                collection.category === :membership_set ||
                    (collection.category === :numeric && length(collection.axes) == 1),
                node)
        end
        return Op === :absolute_values ? port : PrimitivePort(:numeric, ((Op, node.name),))
    elseif Op === :logical_not
        port = resolve(args[1])
        _require_primitive_port(port.category === :boolean, node)
        return port
    elseif Op === :reduce_boolean_axis
        port = resolve(args[1])
        _require_primitive_port(
            port.category === :boolean && length(port.axes) == 2 &&
                args[2] in (1, 2), node)
        return PrimitivePort(:boolean, (port.axes[3 - args[2]],))
    elseif Op in (
        :sum, :maximum, :exact_numeric_sum, :exact_minimum, :exact_maximum, :value_count,
        :scalar_violation, :scalar_membership_violation,
        :reduce_boolean_score)
        port = resolve(args[1])
        valid = if Op === :scalar_violation
            right = args[2] isa Symbol ? resolve(args[2]) : _SCALAR_PORT
            port.category === :numeric && isempty(port.axes) &&
                right.category === :numeric && isempty(right.axes)
        elseif Op === :scalar_membership_violation
            collection = resolve(args[2])
            port == _SCALAR_PORT &&
                (collection.category === :membership_set || collection == _INPUT_PORT)
        elseif Op === :reduce_boolean_score
            port.category === :boolean && length(port.axes) == 1
        elseif Op in (:exact_numeric_sum, :exact_minimum, :exact_maximum, :value_count)
            port.category === :numeric && length(port.axes) == 1
        else
            port.category in (:numeric, :boolean) && length(port.axes) == 1
        end
        _require_primitive_port(valid, node)
        return _SCALAR_PORT
    end
    throw(ArgumentError("no symbolic port contract for $(node.operation)"))
end

"""
A trainable primitive expression. The signature fixes the available choices and
stage types. Each choice is represented by a one-hot genotype block.
"""
struct PrimitiveICN{Kind, C <: NamedTuple} <: AbstractICN
    choices::C
    weights::BitVector
    layers::Vector{CompositionChoiceLayer}
    weightlen::Vector{Int}
    blocks::Vector{NamedTuple{
        (:component, :role, :range), Tuple{Int, Symbol, UnitRange{Int}}}}
    constants::Dict{Symbol, Any}
    parameters::Set{Symbol}
end

function _primitive_network(::Val{Kind}, choices, parameters) where {Kind}
    weightlen = Int[length(options) for options in values(choices)]
    offsets = cumsum(vcat(1, weightlen))
    blocks = [(; component = 0, role, range = offsets[i]:(offsets[i + 1] - 1))
              for (i, role) in enumerate(keys(choices))]
    weights = falses(last(offsets) - 1)
    weights[offsets[1:(end - 1)]] .= true
    layers = [CompositionChoiceLayer(role, true) for role in keys(choices)]
    return PrimitiveICN{Kind, typeof(choices)}(
        choices, weights, layers, weightlen, blocks, Dict{Symbol, Any}(), Set{Symbol}(parameters))
end

composition_weight_blocks(network::PrimitiveICN) = copy(network.blocks)

function check_weights_validity(network::PrimitiveICN, weights::AbstractVector{Bool})
    length(weights) == length(network.weights) ||
        throw(DimensionMismatch("invalid number of primitive weights"))
    return all(block -> count(view(weights, block.range)) == 1, network.blocks)
end

function _selected_primitive_choices(network::PrimitiveICN)
    return (;
        (
        block.role => getproperty(network.choices, block.role)[
            something(findfirst(view(network.weights, block.range)))]
    for block in network.blocks
    )...)
end

function composition_ir(network::PrimitiveICN{Kind}) where {Kind}
    check_weights_validity(network, network.weights) ||
        throw(ArgumentError("invalid primitive weights"))
    return _primitive_ir(
        Val(Kind), _selected_primitive_choices(network), network.parameters)
end

_primitive_operand(operand::Symbol, results, x, parameters) = results[operand]
function _primitive_operand(operand, results, x, parameters)
    _resolve_parameter(operand, x, parameters)
end

function _evaluate_primitive_ir(ir::PrimitiveCompositionIR, x, parameters)
    results = Dict{Symbol, Any}()
    for node in ir.nodes
        operands = map(r -> _primitive_operand(r, results, x, parameters), node.operands)
        results[node.name] = _primitive(Val(node.operation), operands...)
    end
    return results[:result]
end

_primitive_arithmetic_type(::Type{T}) where {T <: Real} = T
_primitive_arithmetic_type(::Type{<:Integer}) = BigInt
_primitive_arithmetic_type(::Type{<:Rational}) = Rational{BigInt}

function _primitive_numeric_type(
        first::AbstractVector{A}, second::AbstractVector{B}) where {A, B}
    nominal = promote_type(A, B)
    isconcretetype(nominal) && return _primitive_arithmetic_type(nominal)
    observed = mapreduce(
        typeof, promote_type, Iterators.flatten((first, second)); init = Union{})
    return observed === Union{} ? Int : _primitive_arithmetic_type(observed)
end

function _primitive_arithmetic(operation, left, right)
    axes(left) == axes(right) ||
        throw(DimensionMismatch("arithmetic operands must share the same axes"))
    type = _primitive_numeric_type(left, right)
    return map((lhs, rhs) -> operation(convert(type, lhs), convert(type, rhs)), left, right)
end

_primitive(::Val{:add}, left, right) = _primitive_arithmetic(+, left, right)
_primitive(::Val{:subtract}, left, right) = _primitive_arithmetic(-, left, right)
_primitive(::Val{:identity}, values) = values
_primitive(::Val{:negate}, values) = map(-, values)
_primitive(::Val{:maximum}, scores) = maximum(scores; init = 0)
_primitive(::Val{:sum}, scores) = sum(scores; init = 0)

function evaluate(network::PrimitiveICN{Kind}, config::Configuration;
        weights_validity = check_weights_validity(network, network.weights), parameters...) where {Kind}
    weights_validity || return Inf
    ir = _primitive_ir(Val(Kind), _selected_primitive_choices(network), network.parameters)
    return _evaluate_primitive_ir(ir, config.x, (; network.constants..., parameters...))
end

"A callable snapshot of the selected primitives."
struct DecodedPrimitiveICN{Kind}
    ir::PrimitiveCompositionIR{Kind}
    constants::Dict{Symbol, Any}
end

function composition(network::PrimitiveICN; name::Symbol = gensym(:atomic_icn))
    return DecodedPrimitiveICN(composition_ir(network), deepcopy(network.constants))
end

function (decoded::DecodedPrimitiveICN)(x; parameters...)
    return _evaluate_primitive_ir(decoded.ir, x, (; decoded.constants..., parameters...))
end

composition_ir(decoded::DecodedPrimitiveICN) = decoded.ir
symbols(ir::PrimitiveCompositionIR; simplified = true) = copy(ir.nodes)
function symbols(network::PrimitiveICN; simplified = true)
    symbols(composition_ir(network); simplified)
end
symbols(decoded::DecodedPrimitiveICN; simplified = true) = symbols(decoded.ir; simplified)

function _primitive_reference_code(name, indices)
    isempty(indices) && return string(name)
    return string(name, '[', join(map(repr, indices), ", "), ']')
end
function _primitive_operand_code(operand::InputReference)
    _primitive_reference_code(:x, operand.indices)
end
function _primitive_operand_code(operand::ParameterReference)
    _primitive_reference_code(operand.name, operand.indices)
end
_primitive_operand_code(operand) = string(operand)

function code(ir::PrimitiveCompositionIR, language::Symbol = :maths;
        name = "composition", simplified = true)
    language === :maths ||
        throw(ArgumentError("primitive expressions currently export :maths"))
    steps = map(ir.nodes) do node
        operands = join(map(_primitive_operand_code, node.operands), ", ")
        return "$(node.name) = $(node.operation)($operands)"
    end
    return "$name(x) = let " * join(steps, "; ") * "; result end"
end

function code(network::PrimitiveICN, language::Symbol = :maths; kwargs...)
    return code(composition_ir(network), language; kwargs...)
end
function code(decoded::DecodedPrimitiveICN, args...; kwargs...)
    code(decoded.ir, args...; kwargs...)
end
function canonical_key(ir::PrimitiveCompositionIR{Kind}; simplified = true) where {Kind}
    return "parameters=" * join(ir.parameters, ',') * "|" *
           code(ir, :maths; name = string(Kind), simplified)
end
function canonical_key(decoded::DecodedPrimitiveICN; simplified = true)
    canonical_key(decoded.ir; simplified)
end
function compose(network::PrimitiveICN; name::Symbol = gensym(:atomic_icn))
    (composition(network; name), code(network, :maths; name = String(name)))
end
incremental_supported(::PrimitiveICN) = false
incremental_supported(::DecodedPrimitiveICN) = false

function composition_workspace_requirements(
        ::Union{PrimitiveICN, DecodedPrimitiveICN}, input_length::Integer)
    !(input_length isa Bool) && 0 <= input_length <= typemax(Int) ||
        throw(ArgumentError("composition workspace input length must be a nonnegative machine count"))
    return (; kind = :none, rows = 0, columns = 0, events = 0)
end

function composition_workspace(
        network::PrimitiveICN, input_length::Integer; type::Type = Float64)
    composition_workspace_requirements(network, input_length)
    return nothing
end

function composition_workspace(decoded::DecodedPrimitiveICN, input_length::Integer;
        type::Type = Float64)
    composition_workspace_requirements(decoded, input_length)
    return nothing
end

"""
    primitive_wiring_candidates(parameters, slots; max_candidates)

Enumerate closed ICN expressions in a sequence of operation slots. Each slot
specifies allowed operations. Operands are selected independently from compatible
parameters and prior outputs. The final slot emits a scalar violation score.
The cap applies to complete structural choices, including equivalent choices
that differ only in unused intermediate nodes.
"""
function primitive_wiring_candidates(parameters::NamedTuple, slots::Tuple;
        max_candidates::Integer)
    max_candidates > 0 || throw(ArgumentError("max_candidates must be positive"))
    !isempty(slots) && all(
        op -> op in (:scalar_violation, :scalar_membership_violation,
            :reduce_boolean_score),
        last(slots)) ||
        throw(ArgumentError("the final slot must contain scalar score operations"))
    all(slot -> !isempty(slot), slots) ||
        throw(ArgumentError("operation slots must be nonempty"))
    inputs = Dict{Any, PrimitivePort}(InputReference() => _INPUT_PORT)
    sources = Any[InputReference()]
    membership_enabled = any(slot -> :scalar_membership_violation in slot, slots)
    for (name, value) in pairs(parameters)
        port = value isa Real ? _SCALAR_PORT :
               (value isa AbstractSet{<:Real} || (membership_enabled &&
                 value isa AbstractRange{<:Real})) ? PrimitivePort(:membership_set, ()) :
               value isa AbstractVector{<:Real} ? _INPUT_PORT :
               value isa AbstractMatrix{<:Real} ? PrimitivePort(:matrix_input, ()) :
               value isa Tuple{Integer, Integer} ? PrimitivePort(:window_layout, ()) :
               nothing
        isnothing(port) && continue
        ref = ParameterReference(name)
        inputs[ref] = port
        push!(sources, ref)
    end
    operators = ((==), (!=), (<), (<=), (>), (>=),
        (ParameterReference(name)
        for (name, value) in pairs(parameters)
        if value isa Function && value !== in && value !== ∉)...)
    membership_sources = Tuple(ParameterReference(name)
    for (name, value) in pairs(parameters)
    if value isa Union{AbstractRange{<:Real}, AbstractSet{<:Real}})
    names = sort!(collect(keys(parameters)); by = string)
    ports = copy(inputs)
    nodes = CompositionPrimitive[]
    programs = DecodedPrimitiveICN{:wired_graph}[]
    seen = Set{String}()
    visited = 0

    function visit!(index)
        if index > length(slots)
            visited += 1
            visited <= max_candidates ||
                throw(ArgumentError("primitive wiring exceeds its candidate budget"))
            live = Set([:result])
            retained = CompositionPrimitive[]
            for node in Iterators.reverse(nodes)
                node.name in live || continue
                push!(retained, node)
                union!(live, filter(argument -> argument isa Symbol, node.operands))
            end
            ir = _checked_primitive_ir(
                Val(:wired_graph), reverse!(retained), names; sources = inputs)
            key = canonical_key(ir)
            if key ∉ seen
                push!(seen, key)
                push!(programs, DecodedPrimitiveICN(ir, Dict{Symbol, Any}()))
            end
            return
        end
        name = index == length(slots) ? :result : Symbol("node_", index)
        vectors = filter(ref -> ports[ref] == _INPUT_PORT, sources)
        scalars = filter(ref -> ports[ref] == _SCALAR_PORT, sources)
        numeric_vectors = filter(
            ref -> ports[ref].category === :numeric &&
                   length(ports[ref].axes) == 1,
            sources)
        for operation in slots[index]
            operands = if operation in (:exact_numeric_sum, :exact_minimum, :exact_maximum,
                :absolute_values, :distinct_values, :value_count)
                Iterators.product(numeric_vectors)
            elseif operation === :select_membership
                sets = filter(ref -> ports[ref].category === :membership_set, sources)
                Iterators.product(numeric_vectors, sets, (in, ∉))
            elseif operation in (:add, :subtract, :multiply_aligned)
                Iterators.product(vectors, vectors)
            elseif operation === :scalar_violation
                Iterators.product(scalars, scalars, operators)
            elseif operation === :scalar_membership_violation
                Iterators.product(scalars, membership_sources, (in, ∉))
            elseif operation === :window_indices
                layouts = filter(ref -> ports[ref].category === :window_layout, sources)
                Iterators.product((InputReference(),), layouts)
            elseif operation === :window_totals
                scopes = filter(ref -> ports[ref].category === :scopes, sources)
                Iterators.product(vectors, scopes)
            elseif operation === :compare_scalar
                Iterators.product(numeric_vectors, scalars, operators)
            elseif operation === :compare
                (args for args in Iterators.product(
                              numeric_vectors, numeric_vectors, operators)
                if ports[args[1]].axes == ports[args[2]].axes)
            elseif operation in (
                :all_index_pairs, :adjacent_index_pairs, :aligned_index_pairs)
                Iterators.product((InputReference(),))
            elseif operation in (:first_indices, :second_indices)
                pair_sources = filter(ref -> ports[ref].category === :pairs, sources)
                Iterators.product(pair_sources)
            elseif operation === :gather
                indices = filter(ref -> ports[ref].category === :indices, sources)
                Iterators.product(vectors, indices, (InputReference(),))
            elseif operation === :gather_columns
                matrices = filter(ref -> ports[ref].category === :matrix_input, sources)
                indices = filter(ref -> ports[ref].category === :indices, sources)
                Iterators.product(matrices, indices, (InputReference(),))
            elseif operation === :pair_row
                Iterators.product(numeric_vectors)
            elseif operation in (
                :add_pair_values_to_rows, :compare_pair_rows, :compare_cross_rows)
                rows = filter(
                    ref -> ports[ref].category === :numeric &&
                           length(ports[ref].axes) == 2,
                    sources)
                if operation === :add_pair_values_to_rows
                    (args for args in Iterators.product(rows, numeric_vectors)
                    if last(ports[args[1]].axes) == only(ports[args[2]].axes))
                else
                    (args for args in Iterators.product(rows, rows, operators)
                    if _paired_rows_compatible(operation, ports[args[1]], ports[args[2]]))
                end
            elseif operation === :reduce_boolean_axis
                grids = filter(
                    ref -> ports[ref].category === :boolean &&
                           length(ports[ref].axes) == 2,
                    sources)
                Iterators.product(grids, (1, 2), (Val(:all), Val(:any)))
            elseif operation === :reduce_boolean_score
                booleans = filter(
                    ref -> ports[ref].category === :boolean &&
                           length(ports[ref].axes) == 1,
                    sources)
                Iterators.product(booleans, (Val(:all), Val(:any)))
            else
                throw(ArgumentError("unsupported operation slot: $operation"))
            end
            for args in operands
                node = CompositionPrimitive(name, operation, args)
                push!(nodes, node)
                ports[name] = _primitive_port(Val(operation), node, ref -> ports[ref])
                push!(sources, name)
                visit!(index + 1)
                pop!(sources)
                delete!(ports, name)
                pop!(nodes)
            end
        end
        return
    end

    visit!(1)
    return programs
end

function _primitive(::Val{:absolute_values}, values)
    map(value -> abs(convert(_primitive_arithmetic_type(typeof(value)), value)), values)
end
_primitive(::Val{:exact_minimum}, values) = minimum(values)
_primitive(::Val{:exact_maximum}, values) = maximum(values)
function _primitive(::Val{:select_membership}, values, collection, relation)
    filter(value -> relation(value, collection), values)
end
_primitive(::Val{:distinct_values}, values) = unique(values)
_primitive(::Val{:value_count}, values) = length(values)
function _primitive(::Val{:align_input_columns}, matrix::AbstractMatrix{<:Real}, x)
    Base.require_one_based_indexing(matrix, x)
    size(matrix, 2) == length(x) ||
        throw(DimensionMismatch("matrix columns must align with the input positions"))
    return matrix
end
function _primitive(::Val{:align_boolean_grid}, mask::AbstractMatrix{Bool}, grid)
    axes(mask) == axes(grid) ||
        throw(DimensionMismatch("mask and grid must share both axes"))
    return mask
end
_primitive(::Val{:boolean_or}, left, right) = left .| right
_primitive(::Val{:grid_column_positions}, values) = Base.OneTo(size(values, 2))
_primitive(::Val{:transpose_grid}, values) = transpose(values)
_primitive(::Val{:compare_order_grid}, left, right) = map(cmp, left, right)
function _primitive(::Val{:first_nonzero_columns}, values)
    return map(eachcol(values)) do column
        position = findfirst(!iszero, column)
        isnothing(position) ? 0 : column[position]
    end
end
function _primitive(::Val{:window_scores}, values, scopes, component, bindings)
    map(scope -> component(view(values, scope); bindings...), scopes)
end
_primitive(::Val{:gather_grid_columns}, values, indices) = view(values, :, indices)
function _primitive(::Val{:add_aligned_grids}, left, right)
    axes(left) == axes(right) || throw(DimensionMismatch("grid axes must align"))
    type = _primitive_numeric_type(vec(left), vec(right))
    return map((a, b) -> convert(type, a) + convert(type, b), left, right)
end
function _primitive(::Val{:compare_grid_scalar}, values, target, relation)
    map(value -> relation(value, target), values)
end
function _primitive(::Val{:bounded_coordinates}, values, indices::Tuple, origins::Tuple)
    length(indices) == length(origins) == ndims(values) ||
        throw(DimensionMismatch("one index and base are required per axis"))
    Base.require_one_based_indexing(values)
    coordinates = map(_scope_position, indices, origins, size(values))
    return any(isnothing, coordinates) ? nothing : coordinates
end
function _primitive(::Val{:at_coordinates}, values, coordinates)
    isnothing(coordinates) ? nothing : values[coordinates...]
end
function _primitive(::Val{:defined_comparison_score}, value, target, relation)
    isnothing(value) ? 1 : Int(!relation(value, target))
end
function _primitive(::Val{:position_labels}, values, origin)
    [big(origin) + position - 1 for position in 1:length(values)]
end
function _primitive(::Val{:bounded_index_vector}, values, indices, origin)
    map(index -> _scope_position(index, origin, length(values)), indices)
end
function _primitive(::Val{:at_index_vector}, values, indices)
    map(index -> isnothing(index) ? nothing : values[index], indices)
end
function _primitive(::Val{:defined_compare_vector}, left, right, relation)
    map((a, b) -> !isnothing(a) && relation(a, b), left, right)
end
function _primitive(::Val{:comparison_indicators}, values, target, relation)
    map(value -> Int(relation(value, target)), values)
end
_primitive(::Val{:add_scalar_scores}, values...) = sum(values)
_primitive(::Val{:index_defined_mask}, indices) = map(!isnothing, indices)
_primitive(::Val{:first_true_index}, mask) = findfirst(identity, mask)
_primitive(::Val{:boolean_equal}, left, right) = left .== right
function _primitive(::Val{:trace_successors}, indices, start)
    visited = falses(length(indices))
    while !isnothing(start) && !visited[start]
        visited[start] = true
        start = indices[start]
    end
    return visited
end
function _primitive(::Val{:propagate_labels}, labels, transitions, starts)
    states = Set(starts)
    for label in labels
        next_states = empty(states)
        for (source, edge_label, target) in transitions
            edge_label == label && source in states && push!(next_states, target)
        end
        states = next_states
        isempty(states) && break
    end
    return states
end
_primitive(::Val{:intersection_count}, states, accepted) = count(in(accepted), states)
function _primitive(::Val{:first_occurrences}, values, queries)
    Base.require_one_based_indexing(values)
    positions = Dict{eltype(values), Int}()
    for (i, value) in pairs(values)
        get!(positions, value, i)
    end
    missing = length(values) + 1
    return [get(positions, query, missing) for query in queries]
end
_primitive(::Val{:consecutive_differences}, values) = diff(values)
function _primitive(::Val{:group_totals}, labels, weights, queries)
    axes(labels) == axes(weights) ||
        throw(DimensionMismatch("group labels and weights must share positions"))
    type = _primitive_numeric_type(weights, weights)
    totals = Dict{eltype(labels), type}()
    for (key, weight) in zip(labels, weights)
        totals[key] = get(totals, key, zero(type)) + convert(type, weight)
    end
    return [get(totals, query, zero(type)) for query in queries]
end
function _primitive(::Val{:align_group_values}, values, totals)
    axes(values) == axes(totals) ||
        throw(DimensionMismatch("one value is required per query key"))
    return values
end
function _primitive(::Val{:compare_group_bounds}, totals, lower, upper)
    map((v, lo, hi) -> lo <= v <= hi, totals, lower, upper)
end
_primitive(::Val{:boolean_and}, left, right) = left .& right

function _paired_rows_compatible(operation, left::PrimitivePort, right::PrimitivePort)
    last(left.axes) == last(right.axes) || return false
    return operation === :compare_cross_rows || left.axes == right.axes ||
           first(right.axes) === :singleton
end
