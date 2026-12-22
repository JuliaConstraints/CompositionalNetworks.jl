const PairCompositionIR = PrimitiveCompositionIR{:pair}
const PairICN = PrimitiveICN{:pair}

_pair_operand(value) = value isa Union{Real, AbstractVector{<:Real}}

function _pair_keyword_supported(name, value)
    name in (:numvars, :dom_size) && return value isa Real
    name === :window && return value isa Tuple{Integer, Integer}
    return value isa Function || _pair_operand(value)
end

"""
    learnable_pair_composition(parameters)

Build a pair grammar for arbitrary-length real assignment vectors. Numeric vector
keywords supply aligned operand sources. Numeric scalar keywords supply broadcast
sources. The callable resolves each selected source at evaluation and requires
aligned vectors to have one entry per input position. Function-valued keywords
are additional relation choices. `numvars` and `dom_size` are
accepted as metadata.
"""
function learnable_pair_composition(parameters::NamedTuple)
    all(_pair_keyword_supported(name, value) for (name, value) in pairs(parameters)) ||
        throw(ArgumentError("pair expressions require numeric aligned operands or a scalar relation"))
    operands = Tuple(ParameterReference(name)
    for (name, value) in pairs(parameters)
    if name ∉ (:numvars, :dom_size) && _pair_operand(value))
    sources = (InputReference(), operands...)
    affine = isempty(operands) ? (:identity,) :
             (:identity, :add_right, :subtract_right, :add_left, :subtract_left)
    pair_indices = isempty(operands) ? (:all_index_pairs, :adjacent_index_pairs) :
                   (:all_index_pairs, :adjacent_index_pairs, :aligned_index_pairs)
    relations = (
        Tuple(ParameterReference(name)
        for (name, value) in pairs(parameters) if value isa Function)...,
        (==), (!=), (<), (<=), (>), (>=))
    choices = (;
        pair_indices,
        left_source = sources,
        right_source = sources,
        offset_source = isempty(operands) ? (nothing,) : operands,
        affine,
        relation = relations,
        reduction = (:sum, :maximum)
    )
    return _primitive_network(Val(:pair), choices, keys(parameters))
end

"""
    learnable_atomic_composition(parameters)

Build a primitive ICN based on the keyword signature. Numeric matrices enable
comparison over independently reduced row and pair axes. A compatible scalar
condition also makes event expressions available in that search space. The vector
grammar offers local comparisons, and a scalar operand enables aggregation before
comparison.
"""
function learnable_atomic_composition(parameters::NamedTuple)
    matrices = Tuple(ParameterReference(name)
    for (name, value) in pairs(parameters)
    if _event_rows(value))
    aligned = Tuple(ParameterReference(name)
    for (name, value) in pairs(parameters)
    if value isa AbstractVector{<:Real})
    scalars = Tuple(ParameterReference(name)
    for (name, value) in pairs(parameters)
    if value isa Real && name ∉ (:numvars, :dom_size))
    if !isempty(matrices)
        relations = Tuple(ParameterReference(name)
        for (name, value) in pairs(parameters)
        if value isa Function && value !== in && value !== ∉)
        scoped = (;
            matrix = matrices, pair_scope = (:all_index_pairs, :adjacent_index_pairs),
            row_operands = length(matrices) == 1 ?
                           (:row_values, :shift_left, :shift_right, :shift_both) :
                           (:row_values, :shift_left, :shift_right,
                :shift_both, :cross_rows, :cross_shifted),
            right_matrix = matrices,
            scoped_relation = ((==), (!=), (<), (<=), relations...),
            first_axis = (1, 2), inner_reduction = (:all, :any), outer_reduction = (
                :all, :any))
        choices = if event_signature_supported(parameters)
            event = learnable_event_composition(parameters)
            (; route = (:event, :scoped), event.choices..., scoped...)
        else
            (; route = (:scoped,), scoped...)
        end
        if !isempty(aligned)
            vector_parameters = (;
                (name => value
            for (name, value) in pairs(parameters)
            if _pair_keyword_supported(name, value))...)
            vector = learnable_pair_composition(vector_parameters)
            vector_choices = (;
                (Symbol(:vector_, key) => value
            for (key, value) in pairs(vector.choices))...)
            if isempty(scalars)
                choices = (;
                    choices..., route = (choices.route..., :local), vector_choices...)
            else
                rows = Tuple(ParameterReference(name, row, Colon())
                for (name, matrix) in pairs(parameters) if _event_rows(matrix)
                for row in axes(matrix, 1))
                choices = (; choices..., route = (choices.route..., :aggregate, :local),
                    vector_choices..., terms = (nothing, aligned..., rows...), target = scalars)
            end
        end
        return _primitive_network(Val(:wired_matrix), choices, keys(parameters))
    end
    pair = learnable_pair_composition(parameters)
    isempty(scalars) && return pair
    choices = (; route = (:local, :aggregate), pair.choices...,
        terms = (nothing, aligned...), target = scalars)
    if get(parameters, :window, nothing) isa Tuple{Integer, Integer}
        choices = (; choices..., route = (choices.route..., :windows),
            window_rhs = (scalars..., map(term -> (; term), (nothing, aligned...))...),
            window_reduction = (:all, :any))
    end
    return _primitive_network(Val(:wired_vector), choices, keys(parameters))
end

const _PAIR_WIRING_BLOCKS = (:pair_indices, :left_source, :right_source, :offset_source,
    :affine, :relation, :reduction)

function _primitive_ir(::Val{:wired_matrix}, selected, parameters)
    names = sort!(collect(parameters); by = string)
    if selected.route in (:local, :aggregate)
        vector = (;
            (key => getproperty(selected, Symbol(:vector_, key))
        for key in _PAIR_WIRING_BLOCKS)...)
        bindings = selected.route === :local ? (; selected.route, vector...) :
                   (; selected.route, vector..., selected.terms, selected.target)
        return PrimitiveCompositionIR{:wired_matrix}(
            _primitive_ir(Val(:wired_vector), bindings, parameters).nodes, names)
    end
    if selected.route === :event
        return PrimitiveCompositionIR{:wired_matrix}(
            _primitive_ir(Val(:event), selected, parameters).nodes, names)
    end
    x = InputReference()
    nodes = CompositionPrimitive[
        CompositionPrimitive(:pairs, selected.pair_scope, (x,)),
        CompositionPrimitive(:left, :first_indices, (:pairs,)),
        CompositionPrimitive(:right, :second_indices, (:pairs,)),
        CompositionPrimitive(:row_left, :gather_columns, (selected.matrix, :left, x))
    ]
    left = :row_left
    right = :row_right
    mode = selected.row_operands
    comparison = :compare_pair_rows
    cross = mode in (:cross_rows, :cross_shifted)
    if mode === :cross_rows
        push!(nodes,
            CompositionPrimitive(right, :gather_columns,
                (selected.right_matrix, :right, x)))
        comparison = :compare_cross_rows
    elseif mode === :shift_left
        push!(nodes,
            CompositionPrimitive(:input_left, :gather, (x, :left, x)),
            CompositionPrimitive(:input_right, :gather, (x, :right, x)),
            CompositionPrimitive(
                :shifted, :add_pair_values_to_rows, (:row_left, :input_left)),
            CompositionPrimitive(right, :pair_row, (:input_right,)))
        left = :shifted
    elseif mode in (:shift_right, :shift_both, :cross_shifted)
        push!(nodes,
            CompositionPrimitive(:input_right, :gather, (x, :right, x)),
            CompositionPrimitive(:matrix_right, :gather_columns,
                (cross ? selected.right_matrix : selected.matrix, :right, x)),
            CompositionPrimitive(
                right, :add_pair_values_to_rows, (:matrix_right, :input_right)))
        if mode in (:shift_both, :cross_shifted)
            push!(nodes,
                CompositionPrimitive(:input_left, :gather, (x, :left, x)),
                CompositionPrimitive(
                    :shifted, :add_pair_values_to_rows, (:row_left, :input_left)))
            left = :shifted
        end
        cross && (comparison = :compare_cross_rows)
    else
        push!(nodes,
            CompositionPrimitive(right, :gather_columns, (selected.matrix, :right, x)))
    end
    push!(nodes,
        CompositionPrimitive(
            :comparisons, comparison, (left, right, selected.scoped_relation)),
        CompositionPrimitive(:inner, :reduce_boolean_axis,
            (:comparisons, selected.first_axis, Val(selected.inner_reduction))),
        CompositionPrimitive(
            :result, :reduce_boolean_score, (:inner, Val(selected.outer_reduction))))
    return _checked_primitive_ir(Val(:wired_matrix), nodes, names)
end

function _primitive(::Val{:gather_columns}, matrix, indices, x)
    Base.require_one_based_indexing(matrix, x)
    size(matrix, 2) == length(x) ||
        throw(DimensionMismatch("a matrix operand requires one column per input position"))
    return view(matrix, :, indices)
end
_primitive(::Val{:pair_row}, values) = reshape(values, 1, :)
function _primitive(::Val{:add_pair_values_to_rows}, matrix, values)
    type = _primitive_numeric_type(vec(matrix), values)
    return convert.(type, matrix) .+ reshape(convert.(type, values), 1, :)
end
function _primitive(::Val{:compare_pair_rows}, left, right, relation)
    axes(left, 2) == axes(right, 2) ||
        throw(DimensionMismatch("comparison operands must share the same pair axis"))
    return broadcast(relation, left, right)
end
function _primitive(::Val{:compare_cross_rows}, left, right, relation)
    axes(left, 2) == axes(right, 2) ||
        throw(DimensionMismatch("comparison operands must share the same pair axis"))
    row_pairs = vec(collect(Iterators.product(axes(left, 1), axes(right, 1))))
    return [relation(left[i, p], right[j, p]) for (i, j) in row_pairs, p in axes(left, 2)]
end

_reduce_boolean(::Val{:all}, values) = all(values)
_reduce_boolean(::Val{:any}, values) = any(values)
function _primitive(::Val{:reduce_boolean_axis}, matrix, axis, reducer)
    return map(
        values -> _reduce_boolean(reducer, values), eachslice(matrix; dims = 3 - axis))
end
function _primitive(::Val{:reduce_boolean_score}, values, reducer)
    Int(!_reduce_boolean(reducer, values))
end

function _primitive_ir(::Val{:wired_vector}, selected, parameters)
    names = sort!(collect(parameters); by = string)
    if selected.route === :local
        return PrimitiveCompositionIR{:wired_vector}(
            _primitive_ir(Val(:pair), selected, parameters).nodes, names)
    end
    x = InputReference()
    nodes = CompositionPrimitive[]
    terms = x
    if !isnothing(selected.terms)
        push!(nodes, CompositionPrimitive(:aligned_indices, :input_indices, (x,)),
            CompositionPrimitive(:weights, :gather, (selected.terms, :aligned_indices, x)),
            CompositionPrimitive(:terms, :multiply_aligned, (x, :weights)))
        terms = :terms
    end
    if selected.route === :windows
        push!(nodes,
            CompositionPrimitive(
                :scopes, :window_indices, (x, ParameterReference(:window))),
            CompositionPrimitive(:totals, :window_totals, (terms, :scopes)))
        rhs = selected.window_rhs
        if rhs isa NamedTuple
            rhs_terms = x
            if !isnothing(rhs.term)
                if isnothing(selected.terms)
                    push!(
                        nodes, CompositionPrimitive(:aligned_indices, :input_indices, (x,)))
                end
                push!(nodes,
                    CompositionPrimitive(
                        :rhs_weights, :gather, (rhs.term, :aligned_indices, x)),
                    CompositionPrimitive(:rhs_terms, :multiply_aligned, (x, :rhs_weights)))
                rhs_terms = :rhs_terms
            end
            push!(nodes,
                CompositionPrimitive(:rhs_totals, :window_totals, (rhs_terms, :scopes)),
                CompositionPrimitive(
                    :tests, :compare, (:totals, :rhs_totals, selected.relation)))
        else
            push!(nodes,
                CompositionPrimitive(
                    :tests, :compare_scalar, (:totals, rhs, selected.relation)))
        end
        push!(nodes,
            CompositionPrimitive(:result, :reduce_boolean_score,
                (:tests, Val(selected.window_reduction))))
    else
        push!(nodes, CompositionPrimitive(:total, :exact_numeric_sum, (terms,)),
            CompositionPrimitive(
                :result, :scalar_violation, (:total, selected.target, selected.relation)))
    end
    return _checked_primitive_ir(Val(:wired_vector), nodes, names)
end

_primitive(::Val{:input_indices}, x) = axes(x, 1)
_primitive(::Val{:multiply_aligned}, left, right) = _primitive_arithmetic(*, left, right)
_primitive(::Val{:scalar_violation}, left, right, relation) = Int(!relation(left, right))
function _primitive(::Val{:scalar_membership_violation}, value, collection, relation)
    Int(!relation(value, collection))
end
function _primitive(::Val{:exact_numeric_sum}, values)
    type = _primitive_numeric_type(values, values)
    return sum(value -> convert(type, value), values; init = zero(type))
end
function _primitive(::Val{:window_indices}, x, layout::Tuple{Integer, Integer})
    stride, width = layout
    stride > 0 && width > 0 ||
        throw(ArgumentError("window stride and width must be positive"))
    Base.require_one_based_indexing(x)
    return [start:(start + width - 1) for start in 1:stride:(length(x) - width + 1)]
end
function _primitive(::Val{:window_indices}, x, layout::Tuple{Integer, Integer, Bool})
    stride, width, circular = layout
    circular || return _primitive(Val(:window_indices), x, (stride, width))
    stride > 0 && width > 0 ||
        throw(ArgumentError("window stride and width must be positive"))
    Base.require_one_based_indexing(x)
    return [[mod1(start + offset, length(x)) for offset in 0:(width - 1)]
            for start in 1:stride:length(x)]
end
function _primitive(::Val{:window_totals}, values, scopes)
    map(scope -> _primitive(Val(:exact_numeric_sum), view(values, scope)), scopes)
end
function _primitive(::Val{:compare_scalar}, values, target, relation)
    map(value -> relation(value, target), values)
end

function _active_wiring_blocks(::PrimitiveICN{:wired_vector}, route)
    route === :local && return _PAIR_WIRING_BLOCKS
    route === :windows && return (:terms, :window_rhs, :relation, :window_reduction)
    return (:terms, :target, :relation)
end

function _active_wiring_blocks(network::PrimitiveICN{:wired_matrix}, route)
    scoped = (
        :matrix, :pair_scope, :row_operands, :right_matrix, :scoped_relation, :first_axis,
        :inner_reduction, :outer_reduction)
    route === :scoped && return scoped
    route === :aggregate && return (:terms, :target, :vector_relation)
    vector = map(key -> Symbol(:vector_, key), _PAIR_WIRING_BLOCKS)
    route === :local && return vector
    return filter(
        role -> role ∉ (:route, :terms, :target) && role ∉ scoped &&
                role ∉ vector,
        keys(network.choices))
end

function visit_structural_weights(visit,
        network::Union{PrimitiveICN{:wired_vector}, PrimitiveICN{:wired_matrix}};
        max_selected_per_nonmutex::Integer = typemax(Int))
    max_selected_per_nonmutex > 0 ||
        throw(ArgumentError("max_selected_per_nonmutex must be positive"))
    weights = falses(length(network.weights))
    route_block = first(network.blocks)
    for (route_bit, route) in zip(route_block.range, network.choices.route)
        weights[route_block.range] .= false
        weights[route_bit] = true
        active = _active_wiring_blocks(network, route)
        blocks = Iterators.drop(network.blocks, 1)
        for block in blocks
            weights[block.range] .= false
            weights[first(block.range)] = true
        end
        selected_blocks = filter(block -> block.role in active, collect(blocks))
        function visit_block!(index)
            index > length(selected_blocks) && return visit(weights)::Bool
            block = selected_blocks[index]
            range = block.range
            weights[range] .= false
            bits = if block.role === :right_matrix
                mode_block = only(item
                for item in selected_blocks if item.role === :row_operands)
                mode = network.choices.row_operands[
                    only(findall(view(weights, mode_block.range)))]
                mode in (:cross_rows, :cross_shifted) ? range :
                (first(range):first(range))
            else
                range
            end
            for bit in bits
                weights[bit] = true
                visit_block!(index + 1) || return false
                weights[bit] = false
            end
            return true
        end
        visit_block!(1) || return false
    end
    return true
end

function _primitive_ir(::Val{:pair}, selected, parameters)
    x = InputReference()
    nodes = CompositionPrimitive[
        CompositionPrimitive(:pairs, selected.pair_indices, (x,)),
        CompositionPrimitive(:left_indices, :first_indices, (:pairs,)),
        CompositionPrimitive(:right_indices, :second_indices, (:pairs,)),
        CompositionPrimitive(
            :left_gather, :gather, (selected.left_source, :left_indices, x)),
        CompositionPrimitive(
            :right_gather, :gather, (selected.right_source, :right_indices, x))
    ]
    left, right = :left_gather, :right_gather
    if selected.affine !== :identity
        left_affine = selected.affine in (:add_left, :subtract_left)
        indices = left_affine ? :left_indices : :right_indices
        operation = selected.affine in (:add_left, :add_right) ? :add : :subtract
        push!(nodes,
            CompositionPrimitive(
                :offset_gather, :gather, (selected.offset_source, indices, x)),
            CompositionPrimitive(:affine_value, operation,
                (left_affine ? left : right, :offset_gather)))
        if left_affine
            left = :affine_value
        else
            right = :affine_value
        end
    end
    push!(nodes,
        CompositionPrimitive(:comparison, :compare, (left, right, selected.relation)),
        CompositionPrimitive(:violations, :logical_not, (:comparison,)),
        CompositionPrimitive(:result, selected.reduction, (:violations,)))
    return _checked_primitive_ir(Val(:pair), nodes, sort!(collect(parameters); by = string))
end

function _primitive(::Val{:all_index_pairs}, values::AbstractVector{<:Real})
    Base.require_one_based_indexing(values)
    return [(left, right) for left in 1:(length(values) - 1)
            for right in (left + 1):length(values)]
end

function _primitive(::Val{:adjacent_index_pairs}, values::AbstractVector{<:Real})
    Base.require_one_based_indexing(values)
    return [(left, left + 1) for left in 1:(length(values) - 1)]
end

function _primitive(::Val{:aligned_index_pairs}, values::AbstractVector{<:Real})
    Base.require_one_based_indexing(values)
    return [(index, index) for index in axes(values, 1)]
end

_primitive(::Val{:first_indices}, pairs) = map(first, pairs)
_primitive(::Val{:second_indices}, pairs) = map(last, pairs)

function _primitive(::Val{:gather}, source::AbstractVector{<:Real}, indices, x)
    Base.require_one_based_indexing(source)
    length(source) == length(x) ||
        throw(DimensionMismatch("a pair operand requires one entry per assignment value"))
    return view(source, indices)
end

_primitive(::Val{:gather}, source::Real, indices, x) = fill(source, length(indices))
_primitive(::Val{:compare}, left, right, relation) = map(relation, left, right)
_primitive(::Val{:logical_not}, comparison) = map(!, comparison)
