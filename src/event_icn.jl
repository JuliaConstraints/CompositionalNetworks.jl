const EventPrimitive = CompositionPrimitive
const EventCompositionIR = PrimitiveCompositionIR{:event}
const EventICN = PrimitiveICN{:event}
const DecodedEventICN = DecodedPrimitiveICN{:event}

function _event_condition_options(parameters)
    # Julia 1.14-rc1 can fail during inference of the nested generator when
    # the signature contains no operator. No condition is possible in that case.
    any(value -> value isa Function, values(parameters)) || return ()
    return Tuple((ParameterReference(operator), ParameterReference(target))
    for (operator, op) in pairs(parameters) if op isa Function
    for (target, val) in pairs(parameters)
    if target ∉ (:numvars, :dom_size) &&
        (val isa Real || ((op === in || op === ∉) &&
          val isa Union{AbstractVector, AbstractSet, Tuple})))
end

_event_rows(values) = values isa AbstractMatrix{<:Real} && size(values, 1) > 0

"""
    event_signature_supported(parameters)

Return whether the keyword signature supplies a nonempty set of numeric aligned rows,
a scalar relation, and a target. Scalar targets and collections for membership
relations are supported.
"""
function event_signature_supported(parameters::NamedTuple)
    return any(_event_rows, values(parameters)) &&
           !isempty(_event_condition_options(parameters))
end

"""
    learnable_event_composition(parameters)

Build a bounded event grammar from the keyword signature. Every numeric row can
independently provide the endpoint operand or the event magnitude. A unit magnitude
is also available. The relation and its target are selected from compatible keyword
operands. No parameter values are stored. Use labelled configurations and an
AbstractICN optimizer to select the network's weights.
"""
function learnable_event_composition(parameters::NamedTuple)
    matrices = Tuple((ParameterReference(name), matrix)
    for (name, matrix) in pairs(parameters) if _event_rows(matrix))
    conditions = _event_condition_options(parameters)
    (isempty(matrices) || isempty(conditions)) &&
        throw(ArgumentError("event expressions require numeric aligned rows and a scalar condition"))
    for (_, matrix) in matrices
        Base.require_one_based_indexing(matrix)
    end
    rows = Tuple((reference, row) for (reference, matrix) in matrices
    for row in axes(matrix, 1))
    choices = (;
        endpoint_row = rows,
        magnitude_row = (rows..., nothing),
        endpoint = (:add, :absolute_endpoint),
        sign = (:identity, :negate),
        order = (:sort_by_key,),
        grouping = (:group_equal_keys,),
        load_scan = (:prefix_sum, :identity),
        count_scan = (:prefix_sum,),
        width = (:successive_difference,),
        scope = (:identity, :intersect_masks),
        exterior = (:append_exterior_witness, :identity),
        condition_operands = conditions,
        condition = (:condition_residual, :violation_indicator),
        weighting = (:identity, :multiply),
        reduction = (:maximum, :sum)
    )
    return _primitive_network(Val(:event), choices, keys(parameters))
end

function _primitive_ir(::Val{:event}, selected, parameters)
    x = InputReference()
    magnitude = if isnothing(selected.magnitude_row)
        EventPrimitive(:magnitude, :unit_values, (x,))
    else
        EventPrimitive(:magnitude, :aligned_row, (selected.magnitude_row..., x))
    end
    nodes = EventPrimitive[
        EventPrimitive(:endpoint_operand, :aligned_row, (selected.endpoint_row..., x)),
        magnitude,
        EventPrimitive(:endpoints, selected.endpoint,
            selected.endpoint === :add ? (x, :endpoint_operand) : (:endpoint_operand,)),
        EventPrimitive(:starts, :min_coordinates, (x, :endpoints)),
        EventPrimitive(:stops, :max_coordinates, (x, :endpoints)),
        EventPrimitive(:widened_magnitude, :widen_values, (:magnitude,)),
        EventPrimitive(:start_magnitude, selected.sign, (:widened_magnitude,)),
        EventPrimitive(:stop_magnitude, :negate, (:start_magnitude,)),
        EventPrimitive(:start_count, :unit_values, (x,)),
        EventPrimitive(:stop_count, :negate, (:start_count,)),
        EventPrimitive(:start_events, :zip_events, (
            :starts, :start_magnitude, :start_count)),
        EventPrimitive(:stop_events, :zip_events, (:stops, :stop_magnitude, :stop_count)),
        EventPrimitive(:events, :concatenate, (:start_events, :stop_events)),
        EventPrimitive(:ordered_events, selected.order, (:events,)),
        EventPrimitive(:event_keys, :event_keys, (:ordered_events,)),
        EventPrimitive(:event_magnitudes, :event_magnitudes, (:ordered_events,)),
        EventPrimitive(:event_counts, :event_counts, (:ordered_events,)),
        EventPrimitive(:groups, selected.grouping, (:event_keys,)),
        EventPrimitive(:keys, :group_representatives, (:event_keys, :groups)),
        EventPrimitive(:load_deltas, :sum_groups, (:event_magnitudes, :groups)),
        EventPrimitive(:count_deltas, :sum_groups, (:event_counts, :groups)),
        EventPrimitive(:load_states, selected.load_scan, (:load_deltas,)),
        EventPrimitive(:count_states, selected.count_scan, (:count_deltas,)),
        EventPrimitive(:widths, selected.width, (:keys,)),
        EventPrimitive(:segment_counts, :at_segment_origins, (:count_states, :widths)),
        EventPrimitive(:segment_loads, :at_segment_origins, (:load_states, :widths)),
        EventPrimitive(:finite_segments, :zip_segments, (:segment_loads, :widths)),
        EventPrimitive(:positive_widths, :positive_values, (:widths,)),
        EventPrimitive(:positive_counts, :positive_values, (:segment_counts,)),
        EventPrimitive(:mask, selected.scope,
            selected.scope === :intersect_masks ? (:positive_widths, :positive_counts) :
            (:positive_widths,)),
        EventPrimitive(:selected_segments, :select_masked, (:finite_segments, :mask)),
        EventPrimitive(:segments, selected.exterior, (:selected_segments,)),
        EventPrimitive(:loads, :loads, (:segments,)),
        EventPrimitive(:segment_widths, :widths, (:segments,)),
        EventPrimitive(:residuals, selected.condition,
            (:loads, selected.condition_operands...)),
        EventPrimitive(:scores, selected.weighting,
            selected.weighting === :multiply ? (:residuals, :segment_widths) :
            (:residuals,)),
        EventPrimitive(:result, selected.reduction, (:scores,))
    ]
    return EventCompositionIR(nodes, sort!(collect(parameters); by = string))
end

function _primitive(::Val{:aligned_row}, rows::AbstractMatrix{<:Real}, row, x)
    Base.require_one_based_indexing(rows, x)
    size(rows, 2) == length(x) ||
        throw(DimensionMismatch("one parameter column is required per assignment value"))
    return view(rows, row, :)
end
_primitive(::Val{:unit_values}, x) = ones(Int, length(x))

_primitive(::Val{:absolute_endpoint}, row) = row

function _event_coordinates(operation, origins, endpoints)
    type = _primitive_numeric_type(origins, endpoints)
    return map(origins, endpoints) do origin, endpoint
        isfinite(origin) && isfinite(endpoint) ||
            throw(ArgumentError("event coordinates must be finite"))
        operation(convert(type, origin), convert(type, endpoint))
    end
end

_primitive(::Val{:min_coordinates}, x, endpoints) = _event_coordinates(min, x, endpoints)
_primitive(::Val{:max_coordinates}, x, endpoints) = _event_coordinates(max, x, endpoints)

function _primitive(::Val{:widen_values}, values)
    type = _primitive_numeric_type(values, values)
    return map(values) do value
        isfinite(value) || throw(ArgumentError("event magnitudes must be finite"))
        convert(type, value)
    end
end

function _primitive(::Val{:zip_events}, keys, magnitudes, counts)
    collect(zip(keys, magnitudes, counts))
end
_primitive(::Val{:concatenate}, first, second) = vcat(first, second)
_primitive(::Val{:sort_by_key}, events) = sort(events; by = first)
_primitive(::Val{:event_keys}, events) = map(first, events)
_primitive(::Val{:event_magnitudes}, events) = map(event -> event[2], events)
_primitive(::Val{:event_counts}, events) = map(last, events)

function _primitive(::Val{:group_equal_keys}, keys)
    groups = UnitRange{Int}[]
    isempty(keys) && return groups
    start = firstindex(keys)
    for i in (start + 1):lastindex(keys)
        if keys[i] != keys[start]
            push!(groups, start:(i - 1))
            start = i
        end
    end
    push!(groups, start:lastindex(keys))
    return groups
end

function _primitive(::Val{:group_representatives}, values, groups)
    eltype(values)[values[first(group)] for group in groups]
end
function _primitive(::Val{:sum_groups}, values, groups)
    eltype(values)[sum(view(values, group)) for group in groups]
end
_primitive(::Val{:prefix_sum}, values) = cumsum(values)
_primitive(::Val{:successive_difference}, keys) = diff(keys)
_primitive(::Val{:at_segment_origins}, states, widths) = view(states, axes(widths, 1))
function _primitive(::Val{:zip_segments}, loads, widths)
    map(WeightedIntervalSegment, loads, widths)
end
_primitive(::Val{:positive_values}, values) = map(value -> value > zero(value), values)
_primitive(::Val{:intersect_masks}, first, second) = first .& second
_primitive(::Val{:select_masked}, values, mask) = values[mask]

function _primitive(::Val{:append_exterior_witness},
        segments::AbstractVector{WeightedIntervalSegment{L, W}}) where {L, W}
    return vcat(segments, WeightedIntervalSegment(zero(L), one(W)))
end

_primitive(::Val{:loads}, segments) = _segment_loads(segments)
_primitive(::Val{:widths}, segments) = _segment_widths(segments)
function _primitive(::Val{:condition_residual}, loads, op, val)
    map(load -> _condition_residual(load, val, op), loads)
end
_primitive(::Val{:violation_indicator}, loads, op, val) = map(load -> !op(load, val), loads)
function _primitive(::Val{:multiply}, residuals, widths)
    map((residual, width) -> iszero(residual) ? zero(residual) : residual * width,
        residuals, widths)
end
