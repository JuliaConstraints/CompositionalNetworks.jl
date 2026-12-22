const _PRIMITIVE_RECORD_FORMAT = "primitive-icn"
const _PRIMITIVE_RECORD_VERSION = 1
const _PRIMITIVE_RECORD_FIELDS = (
    "format", "version", "parameters", "nodes", "constants"
)
const _PRIMITIVE_RECORD_NODE_FIELDS = ("name", "operation", "operands")

# This is the operation grammar emitted by primitive_wiring_candidates.  Keeping
# the arity here also rejects malformed records before symbolic validation.
const _PRIMITIVE_RECORD_ARITY = Dict{Symbol, Int}(
    :exact_numeric_sum => 1, :exact_minimum => 1, :exact_maximum => 1,
    :absolute_values => 1, :distinct_values => 1, :value_count => 1,
    :select_membership => 3, :add => 2, :subtract => 2, :multiply_aligned => 2,
    :scalar_violation => 3, :scalar_membership_violation => 3,
    :window_indices => 2, :window_totals => 2, :compare_scalar => 3,
    :compare => 3, :all_index_pairs => 1, :adjacent_index_pairs => 1,
    :aligned_index_pairs => 1, :first_indices => 1, :second_indices => 1,
    :gather => 3, :gather_columns => 3, :pair_row => 1,
    :add_pair_values_to_rows => 2, :compare_pair_rows => 3,
    :compare_cross_rows => 3, :reduce_boolean_axis => 3,
    :reduce_boolean_score => 2
)

const _PRIMITIVE_RECORD_OPERATORS = (
    ("==", (==)), ("!=", (!=)), ("<", (<)), ("<=", (<=)),
    (">", (>)), (">=", (>=)), ("in", (in)), ("∉", (∉))
)

function _primitive_record_check_symbol(value::Symbol, context)
    text = string(value)
    !isempty(text) && isvalid(text) ||
        throw(ArgumentError("$context must be nonempty valid UTF-8"))
    return value
end

function _primitive_record_parse_symbol(value, context)
    text = _record_string(value, context)
    !isempty(text) && isvalid(text) ||
        throw(ArgumentError("$context must be nonempty valid UTF-8"))
    return Symbol(text)
end

function _primitive_record_parameter_names(value, parser)
    value isa AbstractVector ||
        throw(ArgumentError("primitive parameters must be an array"))
    names = Symbol[]
    seen = Set{Symbol}()
    for item in value
        name = parser(item, "primitive parameter")
        name in seen && throw(ArgumentError("duplicate primitive parameter: $name"))
        push!(names, name)
        push!(seen, name)
    end
    return names
end

# Indexed input references are data, not Julia code.  The supported index
# tags cover the ordinary routing indices while rejecting opaque objects.
function _primitive_record_index(index::Integer)
    index isa Bool && throw(ArgumentError("Boolean primitive indices are unsupported"))
    return _record_constant(index)
end
_primitive_record_index(::Colon) = Dict{String, Any}("type" => "colon")
_primitive_record_index(index::Vector{<:Union{Int32, Int64}}) = _record_constant(index)
function _primitive_record_index(index::UnitRange{<:Union{Int32, Int64}})
    return Dict{String, Any}(
        "type" => "unit_range", "first" => first(index), "last" => last(index)
    )
end
function _primitive_record_index(index::StepRange{T, T}) where {T <: Union{Int32, Int64}}
    return Dict{String, Any}(
        "type" => "step_range", "first" => first(index),
        "step" => step(index), "last" => last(index)
    )
end
function _primitive_record_index(index::Base.OneTo{<:Union{Int32, Int64}})
    Dict{String, Any}("type" => "one_to", "last" => last(index))
end
function _primitive_record_index(index::Tuple)
    Dict{String, Any}("type" => "index_tuple", "items" => _primitive_record_indices(index))
end
function _primitive_record_index(index)
    throw(ArgumentError(
        "unsupported primitive index type: $(typeof(index))"
    ))
end

function _primitive_record_indices(indices)
    indices isa Tuple || throw(ArgumentError("primitive reference indices must be a tuple"))
    return Any[_primitive_record_index(index) for index in indices]
end

function _primitive_record_restore_index(value)
    data = _record_dict(value, "primitive index")
    haskey(data, "type") || throw(ArgumentError("primitive index lacks a type"))
    tag = _record_string(data["type"], "primitive index type")
    if tag == "colon"
        _record_exact_keys(data, ("type",), "colon index")
        return Colon()
    elseif tag == "unit_range"
        _record_exact_keys(data, ("type", "first", "last"), "unit range index")
        first_value = _record_int(data["first"], "unit range first")
        last_value = _record_int(data["last"], "unit range last")
        return UnitRange(first_value, last_value)
    elseif tag == "step_range"
        _record_exact_keys(data, ("type", "first", "step", "last"), "step range index")
        first_value = _record_int(data["first"], "step range first")
        step_value = _record_int(data["step"], "step range step")
        last_value = _record_int(data["last"], "step range last")
        step_value != 0 || throw(ArgumentError("step range step must be nonzero"))
        return StepRange(first_value, step_value, last_value)
    elseif tag == "one_to"
        _record_exact_keys(data, ("type", "last"), "one-to index")
        last_value = _record_int(data["last"], "one-to last")
        last_value >= 0 || throw(ArgumentError("one-to index must be nonnegative"))
        return Base.OneTo(last_value)
    elseif tag == "index_tuple"
        _record_exact_keys(data, ("type", "items"), "tuple index")
        items = data["items"]
        items isa AbstractVector ||
            throw(ArgumentError("tuple index items must be an array"))
        return Tuple([_primitive_record_restore_index(item) for item in items])
    end
    index = _restore_constant(data)
    index isa Union{Int32, Int64, Vector{Int32}, Vector{Int64}} ||
        throw(ArgumentError("unsupported primitive index tag: $tag"))
    return index
end

function _primitive_record_restore_indices(value)
    value isa AbstractVector ||
        throw(ArgumentError("primitive reference indices must be an array"))
    return Tuple([_primitive_record_restore_index(item) for item in value])
end

function _primitive_record_operand(operand::Symbol)
    Dict{String, Any}("type" => "node", "name" => string(operand))
end
function _primitive_record_operand(operand::InputReference)
    return Dict{String, Any}(
        "type" => "input", "indices" => _primitive_record_indices(operand.indices)
    )
end
function _primitive_record_operand(operand::ParameterReference)
    _primitive_record_check_symbol(operand.name, "primitive parameter reference")
    isempty(operand.indices) || throw(ArgumentError(
        "indexed parameter references are not supported by primitive records"
    ))
    return Dict{String, Any}(
        "type" => "parameter", "name" => string(operand.name), "indices" => Any[]
    )
end
function _primitive_record_operand(operand::Val)
    if operand isa Val{:all}
        value = "all"
    elseif operand isa Val{:any}
        value = "any"
    else
        throw(ArgumentError("unsupported primitive Val operand"))
    end
    return Dict{String, Any}("type" => "val", "value" => value)
end
function _primitive_record_operand(operand::Function)
    for (name, operator) in _PRIMITIVE_RECORD_OPERATORS
        operand === operator &&
            return Dict{String, Any}("type" => "operator", "name" => name)
    end
    throw(ArgumentError("opaque function operands are not supported"))
end
function _primitive_record_operand(operand)
    Dict{String, Any}("type" => "literal", "value" => _record_constant(operand))
end

function _primitive_record_restore_operand(value, parameters, seen)
    data = _record_dict(value, "primitive operand")
    haskey(data, "type") || throw(ArgumentError("primitive operand lacks a type"))
    tag = _record_string(data["type"], "primitive operand type")
    if tag == "node"
        _record_exact_keys(data, ("type", "name"), "node operand")
        name = _primitive_record_parse_symbol(data["name"], "node operand name")
        name in seen ||
            throw(ArgumentError("node operand does not reference an earlier node: $name"))
        return name
    elseif tag == "input"
        _record_exact_keys(data, ("type", "indices"), "input operand")
        indices = _primitive_record_restore_indices(data["indices"])
        return InputReference(indices...)
    elseif tag == "parameter"
        _record_exact_keys(data, ("type", "name", "indices"), "parameter operand")
        name = _primitive_record_parse_symbol(data["name"], "parameter operand name")
        name in parameters || throw(ArgumentError("undeclared primitive parameter: $name"))
        indices = _primitive_record_restore_indices(data["indices"])
        isempty(indices) || throw(ArgumentError(
            "indexed parameter references are not supported by primitive records"
        ))
        return ParameterReference(name)
    elseif tag == "operator"
        _record_exact_keys(data, ("type", "name"), "operator operand")
        name = _record_string(data["name"], "operator operand name")
        for (candidate, operator) in _PRIMITIVE_RECORD_OPERATORS
            name == candidate && return operator
        end
        throw(ArgumentError("unknown primitive operator: $name"))
    elseif tag == "val"
        _record_exact_keys(data, ("type", "value"), "Val operand")
        name = _record_string(data["value"], "Val operand value")
        name == "all" && return Val(:all)
        name == "any" && return Val(:any)
        throw(ArgumentError("unknown primitive Val operand: $name"))
    elseif tag == "literal"
        _record_exact_keys(data, ("type", "value"), "literal operand")
        operand = _restore_constant(data["value"])
        operand isa Symbol &&
            throw(ArgumentError("literal Symbol operands are unsupported"))
        return operand
    end
    throw(ArgumentError("unknown primitive operand type: $tag"))
end

function _primitive_record_port(value, membership_enabled)
    if value isa Real
        return _SCALAR_PORT
    elseif value isa AbstractSet{<:Real} ||
           (membership_enabled && value isa AbstractRange{<:Real})
        return PrimitivePort(:membership_set, ())
    elseif value isa AbstractVector{<:Real}
        return _INPUT_PORT
    elseif value isa AbstractMatrix{<:Real}
        return PrimitivePort(:matrix_input, ())
    elseif value isa Tuple{Integer, Integer}
        return PrimitivePort(:window_layout, ())
    end
    return nothing
end

function _primitive_record_sources(nodes, constants)
    sources = Dict{Any, PrimitivePort}()
    membership_enabled = any(node -> node.operation === :scalar_membership_violation, nodes)
    for node in nodes, operand in node.operands

        operand isa ParameterReference || continue
        haskey(constants, operand.name) || continue
        port = _primitive_record_port(constants[operand.name], membership_enabled)
        isnothing(port) || (sources[operand] = port)
    end
    return sources
end

function _primitive_record_checked_ir(nodes, parameters, constants)
    sources = _primitive_record_sources(nodes, constants)
    try
        return _checked_primitive_ir(
            Val(:wired_graph), nodes, parameters; sources = sources
        )
    catch error
        throw(ArgumentError("invalid wired primitive graph: " * sprint(showerror, error)))
    end
end

function _primitive_record_validate_graph(nodes, parameters, constants)
    nodes isa AbstractVector && !isempty(nodes) ||
        throw(ArgumentError("primitive record must contain at least one node"))
    seen = Set{Symbol}()
    for node in nodes
        node isa CompositionPrimitive || throw(ArgumentError("invalid primitive node"))
        name = _primitive_record_check_symbol(node.name, "primitive node name")
        name in seen && throw(ArgumentError("duplicate primitive node: $name"))
        operation = node.operation
        haskey(_PRIMITIVE_RECORD_ARITY, operation) ||
            throw(ArgumentError("unsupported primitive operation: $operation"))
        operands = node.operands
        operands isa Tuple || throw(ArgumentError("primitive operands must be a tuple"))
        length(operands) == _PRIMITIVE_RECORD_ARITY[operation] ||
            throw(ArgumentError("wrong operand count for primitive operation: $operation"))
        for operand in operands
            if operand isa Symbol
                _primitive_record_check_symbol(operand, "primitive node reference")
                operand in seen || throw(ArgumentError(
                    "primitive node reference is not earlier: $operand"
                ))
            elseif operand isa ParameterReference
                operand.name in parameters ||
                    throw(ArgumentError("undeclared primitive parameter: $(operand.name)"))
            end
            _primitive_record_operand(operand)
        end
        push!(seen, name)
    end
    last(nodes).name === :result ||
        throw(ArgumentError("the last primitive node must be named result"))
    return _primitive_record_checked_ir(nodes, parameters, constants)
end

"""
    composition_record(decoded::DecodedPrimitiveICN{:wired_graph})

Return a versioned, TOML-compatible snapshot of a wired primitive graph.  The
record contains data only: node references, declared parameters, whitelisted
operators and explicitly tagged literals.  Opaque functions and unsupported
operations are refused.  Runtime parameter values are not captured; a parameter
reference that needs a symbolic port must have a representable default in
`decoded.constants`.
"""
function composition_record(decoded::DecodedPrimitiveICN{:wired_graph})
    ir = decoded.ir
    parameters = _primitive_record_parameter_names(
        ir.parameters, _primitive_record_check_symbol
    )
    all(key -> key isa Symbol, keys(decoded.constants)) ||
        throw(ArgumentError("primitive constant names must be Symbols"))
    _primitive_record_validate_graph(ir.nodes, parameters, decoded.constants)
    return Dict{String, Any}(
        "format" => _PRIMITIVE_RECORD_FORMAT,
        "version" => _PRIMITIVE_RECORD_VERSION,
        "parameters" => String[string(name) for name in parameters],
        "nodes" => [Dict{String, Any}(
             "name" => string(node.name),
             "operation" => string(node.operation),
             "operands" => Any[_primitive_record_operand(operand)
                 for operand in node.operands]
         ) for node in ir.nodes],
        "constants" => _record_constant(decoded.constants)
    )
end

function _primitive_record_restore_constants(value)
    constants = _restore_constant(value)
    constants isa AbstractDict ||
        throw(ArgumentError("primitive constants must be a dictionary"))
    result = Dict{Symbol, Any}()
    for (key, item) in constants
        key isa Symbol || throw(ArgumentError("primitive constant names must be Symbols"))
        result[key] = item
    end
    return result
end

"""Rebuild a wired primitive from its validated, TOML-compatible record."""
function _restore_primitive(record)
    data = _record_exact_keys(record, _PRIMITIVE_RECORD_FIELDS, "primitive record")
    _record_string(data["format"], "primitive record format") == _PRIMITIVE_RECORD_FORMAT ||
        throw(ArgumentError("unsupported primitive record format"))
    _record_int(data["version"], "primitive record version") == _PRIMITIVE_RECORD_VERSION ||
        throw(ArgumentError("unsupported primitive record version"))
    parameters = _primitive_record_parameter_names(
        data["parameters"], _primitive_record_parse_symbol
    )
    parameter_set = Set(parameters)
    constants = _primitive_record_restore_constants(data["constants"])
    node_data = data["nodes"]
    node_data isa AbstractVector || throw(ArgumentError("primitive nodes must be an array"))
    nodes = CompositionPrimitive[]
    seen = Set{Symbol}()
    for item in node_data
        node = _record_exact_keys(item, _PRIMITIVE_RECORD_NODE_FIELDS, "primitive node")
        name = _primitive_record_parse_symbol(node["name"], "primitive node name")
        name in seen && throw(ArgumentError("duplicate primitive node: $name"))
        operation = _primitive_record_parse_symbol(node["operation"], "primitive operation")
        haskey(_PRIMITIVE_RECORD_ARITY, operation) ||
            throw(ArgumentError("unsupported primitive operation: $operation"))
        operand_data = node["operands"]
        operand_data isa AbstractVector ||
            throw(ArgumentError("primitive operands must be an array"))
        length(operand_data) == _PRIMITIVE_RECORD_ARITY[operation] ||
            throw(ArgumentError("wrong operand count for primitive operation: $operation"))
        operands = Tuple(
            _primitive_record_restore_operand(operand, parameter_set, seen)
        for operand in operand_data
        )
        push!(nodes, CompositionPrimitive(name, operation, operands))
        push!(seen, name)
    end
    ir = _primitive_record_validate_graph(nodes, parameters, constants)
    return DecodedPrimitiveICN{:wired_graph}(ir, constants)
end
