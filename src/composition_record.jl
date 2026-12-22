"""
    composition_record(compiled::Composition) -> Dict{String,Any}

Return a versioned, TOML-compatible snapshot of a compiled standard ICN.
Only built-in layer catalogues and package-generated callables are accepted.
The record contains data, not Julia source, closures, workspaces or serialized
objects; runtime keyword values are deliberately not captured. Throw
`ArgumentError` when the snapshot cannot be represented without losing
information.
The input must be the unmodified snapshot returned by `composition(::ICN)`;
manually assembled wrappers are outside the persistence contract.
"""
function composition_record(compiled::Composition)
    network = compiled.network
    network isa ICN || throw(ArgumentError(
        "only a Composition retaining a standard ICN can be recorded"
    ))
    parentmodule(compiled.f) === CompositionalNetworks || throw(ArgumentError(
        "opaque composition callables cannot be recorded"
    ))
    layers = network.layers
    layers isa AbstractVector || throw(ArgumentError(
        "the ICN layer catalogue is not supported for recording"
    ))
    for layer in layers
        layer isa LayerCore || throw(ArgumentError("unsupported ICN layer catalogue"))
        name = string(layer.name)
        haskey(_COMPOSITION_RECORD_LAYERS, name) || throw(ArgumentError(
            "unsupported ICN layer for recording: $name"
        ))
        _record_same_layer_catalogue(layer, _COMPOSITION_RECORD_LAYERS[name]) ||
            throw(ArgumentError("modified ICN layer catalogue: $name"))
    end

    full_weights = _record_bool_vector(
        collect(parent(network.weights)), "ICN catalogue weights"
    )
    indices = _record_int_vector(
        collect(parentindices(network.weights)[1]), "ICN weight indices"
    )
    weight_lengths = _record_int_vector(collect(network.weightlen), "ICN weight lengths")
    length(indices) == length(network.weights) || throw(ArgumentError(
        "the ICN compact weight view is inconsistent"
    ))
    _record_validate_layout(
        layers, full_weights, indices, weight_lengths, network.parameters)

    selected = _record_selected_operations(layers, full_weights)
    selected == _selected_operation_names(network) || throw(ArgumentError(
        "catalogue weights and the compact ICN view select different operations"
    ))
    check_weights_validity(network, network.weights) || throw(ArgumentError(
        "cannot record invalid ICN weights"
    ))

    parameters = sort!(collect(network.parameters); by = string)
    compiled.ir.parameters == parameters || throw(ArgumentError(
        "compiled composition parameters do not match its ICN"
    ))
    _record_same_layers(_raw_composition_layers(network), compiled.ir.raw_layers) ||
        throw(ArgumentError("compiled composition layers do not match its ICN"))
    all(key -> key isa Symbol, keys(network.constants)) || throw(ArgumentError(
        "ICN constant names must be Symbols"
    ))
    connection = _record_int_vector(collect(network.connection), "ICN connection")
    all(index -> 0 <= index <= typemax(UInt32), connection) || throw(ArgumentError(
        "ICN connection indices must fit UInt32"
    ))

    return Dict{String, Any}(
        "format" => _COMPOSITION_RECORD_FORMAT,
        "version" => _COMPOSITION_RECORD_VERSION,
        "parameters" => String[_record_symbol(parameter) for parameter in parameters],
        "layers" => [Dict{String, Any}(
             "name" => string(layer.name),
             "operations" =>
                 String[_record_symbol(operation) for operation in selected[index]]
         ) for (index, layer) in enumerate(layers)],
        "weights" => full_weights,
        "weight_indices" => indices,
        "weight_lengths" => weight_lengths,
        "connection" => connection,
        "constants" => _record_constant(network.constants)
    )
end

"""
    restore_composition(record) -> Composition

Rebuild a standard ICN from a `composition_record` dictionary, including after
TOML parsing. Operation and layer names are resolved only against the built-in
catalogues. Unknown fields, versions, operations, invalid weights or parameters,
and unsupported constant types throw `ArgumentError`; no record text is evaluated
as Julia code.
"""
function restore_composition(record)
    if record isa AbstractDict && get(record, "format", nothing) == _PRIMITIVE_RECORD_FORMAT
        return _restore_primitive(record)
    end
    data = _record_exact_keys(record, _COMPOSITION_RECORD_FIELDS, "composition record")
    _record_string(data["format"], "record format") == _COMPOSITION_RECORD_FORMAT ||
        throw(ArgumentError("unsupported composition record format"))
    _record_int(data["version"], "record version") == _COMPOSITION_RECORD_VERSION ||
        throw(ArgumentError("unsupported composition record version"))

    parameter_names = _record_string_vector(data["parameters"], "record parameters")
    length(unique(parameter_names)) == length(parameter_names) ||
        throw(ArgumentError("duplicate composition parameter"))
    parameters = Set([Symbol(name) for name in parameter_names])

    layer_data = data["layers"]
    layer_data isa AbstractVector || throw(ArgumentError("record layers must be an array"))
    layers = AbstractLayer[]
    operations = Vector{Vector{Symbol}}()
    for (index, item) in enumerate(layer_data)
        layer_record = _record_exact_keys(item, ("name", "operations"), "record layer")
        name = _record_string(layer_record["name"], "record layer name")
        haskey(_COMPOSITION_RECORD_LAYERS, name) ||
            throw(ArgumentError("unknown ICN layer: $name"))
        layer = _COMPOSITION_RECORD_LAYERS[name]
        names = _record_string_vector(layer_record["operations"], "record operations")
        length(unique(names)) == length(names) ||
            throw(ArgumentError("duplicate operation in layer $name"))
        selected = Symbol[]
        for operation_name in names
            operation = Symbol(operation_name)
            any(==(operation), keys(layer.fn)) ||
                throw(ArgumentError("unknown operation $name.$operation_name"))
            push!(selected, operation)
        end
        push!(layers, layer)
        push!(operations, selected)
    end

    full_weights = _record_bool_vector(data["weights"], "record weights")
    expected_weights = sum(length(layer.fn) for layer in layers)
    length(full_weights) == expected_weights || throw(ArgumentError(
        "record weights do not match the layer catalogues"
    ))
    _record_selected_operations(layers, full_weights) == operations ||
        throw(ArgumentError("record operations do not match record weights"))

    indices = _record_int_vector(data["weight_indices"], "record weight indices")
    weight_lengths = _record_int_vector(data["weight_lengths"], "record weight lengths")
    _record_validate_layout(layers, full_weights, indices, weight_lengths, parameters)

    connection_data = _record_int_vector(data["connection"], "record connection")
    connection = UInt32[]
    for index in connection_data
        index >= 0 && UInt64(index) <= UInt64(typemax(UInt32)) ||
            throw(ArgumentError("record connection index does not fit UInt32"))
        push!(connection, UInt32(index))
    end
    constants = _restore_constant(data["constants"])
    constants isa Dict && all(key -> key isa Symbol, keys(constants)) ||
        throw(ArgumentError("ICN constants must be a dictionary with Symbol keys"))

    network = ICN(
        Val(:composition_record), full_weights, parameters, layers, connection,
        weight_lengths, constants, indices
    )
    check_weights_validity(network, network.weights) ||
        throw(ArgumentError("record contains invalid ICN weights"))
    _selected_operation_names(network) == operations ||
        throw(ArgumentError("restored ICN view changes the selected operations"))
    return composition(network; name = gensym(:restored_composition))
end

const _COMPOSITION_RECORD_FORMAT = "CompositionalNetworks.ICN"
const _COMPOSITION_RECORD_VERSION = 1
const _COMPOSITION_RECORD_FIELDS = (
    "format", "version", "parameters", "layers", "weights", "weight_indices",
    "weight_lengths", "connection", "constants"
)
const _COMPOSITION_RECORD_LAYERS = Dict{String, AbstractLayer}(
    "Transformation" => Transformation,
    "Arithmetic" => Arithmetic,
    "Aggregation" => Aggregation,
    "Comparison" => Comparison,
    "SimpleFilter" => SimpleFilter,
    "PairedMap" => PairedMap,
    "PairMask" => PairMask,
    "GroupReduction" => GroupReduction,
    "EventMap" => EventMap,
    "ActiveEventMap" => ActiveEventMap,
    "SegmentMap" => SegmentMap,
    "Pointwise" => Pointwise,
    "Language" => Language
)

function _record_dict(value, context)
    value isa AbstractDict || throw(ArgumentError("$context must be a dictionary"))
    all(key -> key isa AbstractString, keys(value)) ||
        throw(ArgumentError("$context keys must be strings"))
    return value
end

function _record_exact_keys(value, expected, context)
    data = _record_dict(value, context)
    actual = Set(String[key for key in keys(data)])
    actual == Set(String[key for key in expected]) ||
        throw(ArgumentError("$context has missing or unsupported fields"))
    return data
end

function _record_string(value, context)
    value isa AbstractString || throw(ArgumentError("$context must be a string"))
    result = String(value)
    isvalid(result) || throw(ArgumentError("$context must be valid UTF-8"))
    return result
end

_record_symbol(value::Symbol) = _record_string(string(value), "composition symbol")

function _record_string_vector(value, context)
    value isa AbstractVector || throw(ArgumentError("$context must be an array"))
    return [_record_string(item, context) for item in value]
end

function _record_int(value, context)
    value isa Integer && !(value isa Bool) ||
        throw(ArgumentError("$context must be an integer"))
    converted = try
        Int(value)
    catch
        throw(ArgumentError("$context does not fit Int"))
    end
    value == converted || throw(ArgumentError("$context does not fit Int"))
    return converted
end

function _record_int_vector(value, context)
    value isa AbstractVector || throw(ArgumentError("$context must be an array"))
    return [_record_int(item, context) for item in value]
end

function _record_bool_vector(value, context)
    value isa AbstractVector || throw(ArgumentError("$context must be an array"))
    all(item -> item isa Bool, value) ||
        throw(ArgumentError("$context must contain only Booleans"))
    return Bool[item for item in value]
end

function _record_selected_operations(layers, full_weights)
    length(full_weights) == sum(length(layer.fn) for layer in layers) ||
        throw(ArgumentError("weight catalogue length does not match its layers"))
    selected = Vector{Vector{Symbol}}()
    offset = 0
    for layer in layers
        names = collect(keys(layer.fn))
        block = full_weights[(offset + 1):(offset + length(names))]
        push!(selected, Symbol[names[index] for index in eachindex(names) if block[index]])
        offset += length(names)
    end
    return selected
end

function _record_validate_layout(layers, full_weights, indices, weight_lengths, parameters)
    length(weight_lengths) == length(layers) ||
        throw(ArgumentError("one weight length is required per layer"))
    all(length -> length >= 0, weight_lengths) ||
        throw(ArgumentError("weight lengths must be nonnegative"))
    sum(weight_lengths) == length(indices) ||
        throw(ArgumentError("weight lengths and indices have different sizes"))
    length(full_weights) == sum(length(layer.fn) for layer in layers) ||
        throw(ArgumentError("weight catalogue length does not match its layers"))
    all(index -> 1 <= index <= length(full_weights), indices) ||
        throw(ArgumentError("weight index outside the operation catalogue"))
    for index in 2:length(indices)
        indices[index] > indices[index - 1] ||
            throw(ArgumentError("weight indices must be strictly increasing"))
    end

    catalogue_offset = 0
    compact_offset = 1
    for (layer, width) in zip(layers, weight_lengths)
        names = collect(keys(layer.fn))
        for _ in 1:width
            parent_index = indices[compact_offset]
            catalogue_offset < parent_index <= catalogue_offset + length(names) ||
                throw(ArgumentError("weight index belongs to another layer"))
            operation = names[parent_index - catalogue_offset]
            _record_check_operation_parameters(layer, operation, parameters)
            compact_offset += 1
        end
        catalogue_offset += length(names)
    end
    return nothing
end

function _record_check_operation_parameters(layer, operation, parameters)
    extracted = extract_parameters(
        layer.fn[operation];
        parameters = append!(
            copy(USUAL_CONSTRAINT_PARAMETERS),
            [:numvars, :dom_size, :op_filter, :filter_val]
        )
    )
    isempty(extracted) || all(name -> name in parameters, extracted[1]) ||
        throw(ArgumentError("operation $(layer.name).$operation lacks required parameters"))
    return nothing
end

function _record_same_layer_catalogue(layer::LayerCore, known::LayerCore)
    return layer.name === known.name &&
           layer.mutex === known.mutex &&
           layer.argtype == known.argtype &&
           repr(layer.fnexprs) == repr(known.fnexprs) &&
           collect(keys(layer.fn)) == collect(keys(known.fn)) &&
           all(operation -> layer.fn[operation] === known.fn[operation], keys(known.fn))
end

function _record_same_layers(left, right)
    length(left) == length(right) || return false
    return all(
        left[index].name === right[index].name &&
            left[index].operations == right[index].operations
    for index in eachindex(left)
    )
end

# Constants use explicit tags so TOML never has to represent Julia objects or
# infer whether a string denotes a String or a Symbol. Container element types
# are limited to these scalar tags or Any; other container types are refused.
function _record_type_tag(::Type{T}) where {T}
    T === Any && return "any"
    T === Bool && return "bool"
    T === Int32 && return "int32"
    T === Int64 && return "int64"
    T === Float64 && return "float64"
    T === String && return "string"
    T === Symbol && return "symbol"
    T === Nothing && return "nothing"
    throw(ArgumentError("unsupported composition constant container type: $T"))
end

function _record_type_from_tag(tag)
    tag == "any" && return Any
    tag == "bool" && return Bool
    tag == "int32" && return Int32
    tag == "int64" && return Int64
    tag == "float64" && return Float64
    tag == "string" && return String
    tag == "symbol" && return Symbol
    tag == "nothing" && return Nothing
    throw(ArgumentError("unsupported composition constant type tag: $tag"))
end

_record_constant(value::Bool) = Dict{String, Any}("type" => "bool", "value" => value)
function _record_constant(value::Int32)
    Dict{String, Any}("type" => "int32", "value" => Int64(value))
end
_record_constant(value::Int64) = Dict{String, Any}("type" => "int64", "value" => value)
function _record_constant(value::Float64)
    isfinite(value) ||
        throw(ArgumentError("non-finite composition constants are unsupported"))
    return Dict{String, Any}("type" => "float64", "value" => value)
end
function _record_constant(value::String)
    isvalid(value) || throw(ArgumentError("composition strings must be valid UTF-8"))
    return Dict{String, Any}("type" => "string", "value" => value)
end
function _record_constant(value::Symbol)
    Dict{String, Any}(
        "type" => "symbol", "value" => _record_symbol(value)
    )
end
_record_constant(::Nothing) = Dict{String, Any}("type" => "nothing")

function _record_constant(value::Vector)
    return Dict{String, Any}(
        "type" => "vector",
        "element" => _record_type_tag(eltype(value)),
        "items" => Any[_record_constant(item) for item in value]
    )
end

function _record_constant(value::Tuple)
    return Dict{String, Any}(
        "type" => "tuple", "items" => Any[_record_constant(item) for item in value]
    )
end

function _record_constant(value::NamedTuple)
    return Dict{String, Any}(
        "type" => "namedtuple",
        "names" => String[_record_symbol(name) for name in keys(value)],
        "items" => Any[_record_constant(item) for item in values(value)]
    )
end

function _record_constant(value::Dict)
    entries = Any[Dict{String, Any}("key" => _record_constant(key), "value" =>
                      _record_constant(item))
                  for (key, item) in value]
    sort!(entries; by = entry -> repr(entry["key"]))
    return Dict{String, Any}(
        "type" => "dict",
        "key_type" => _record_type_tag(keytype(value)),
        "value_type" => _record_type_tag(valtype(value)),
        "entries" => entries
    )
end

function _record_constant(value)
    throw(ArgumentError(
        "unsupported composition constant type: $(typeof(value))"
    ))
end

function _restore_constant(value)
    data = _record_dict(value, "composition constant")
    haskey(data, "type") || throw(ArgumentError("composition constant lacks a type"))
    tag = _record_string(data["type"], "composition constant type")
    if tag == "vector"
        _record_exact_keys(data, ("type", "element", "items"), "vector constant")
        element = _record_type_from_tag(_record_string(data["element"], "vector element type"))
        items = data["items"]
        items isa AbstractVector ||
            throw(ArgumentError("vector constant items must be an array"))
        decoded = [_restore_constant(item) for item in items]
        return _record_typed_vector(decoded, element)
    elseif tag == "tuple"
        _record_exact_keys(data, ("type", "items"), "tuple constant")
        items = data["items"]
        items isa AbstractVector ||
            throw(ArgumentError("tuple constant items must be an array"))
        return Tuple([_restore_constant(item) for item in items])
    elseif tag == "namedtuple"
        _record_exact_keys(data, ("type", "names", "items"), "named tuple constant")
        names = _record_string_vector(data["names"], "named tuple names")
        length(unique(names)) == length(names) ||
            throw(ArgumentError("duplicate named tuple field"))
        items = data["items"]
        items isa AbstractVector ||
            throw(ArgumentError("named tuple items must be an array"))
        length(names) == length(items) ||
            throw(ArgumentError("named tuple names and items differ"))
        decoded = Tuple([_restore_constant(item) for item in items])
        return NamedTuple{Tuple([Symbol(name) for name in names])}(decoded)
    elseif tag == "dict"
        _record_exact_keys(data, ("type", "key_type", "value_type", "entries"), "dict constant")
        key_type = _record_type_from_tag(_record_string(data["key_type"], "dict key type"))
        value_type = _record_type_from_tag(_record_string(data["value_type"], "dict value type"))
        entries = data["entries"]
        entries isa AbstractVector ||
            throw(ArgumentError("dict constant entries must be an array"))
        result = Dict{key_type, value_type}()
        for item in entries
            entry = _record_exact_keys(item, ("key", "value"), "dict constant entry")
            key = _restore_constant(entry["key"])
            decoded = _restore_constant(entry["value"])
            _record_check_constant_type(key, key_type)
            _record_check_constant_type(decoded, value_type)
            haskey(result, key) && throw(ArgumentError("duplicate dictionary key"))
            result[key] = decoded
        end
        return result
    elseif tag == "nothing"
        _record_exact_keys(data, ("type",), "nothing constant")
        return nothing
    elseif tag in ("bool", "int32", "int64", "float64", "string", "symbol")
        _record_exact_keys(data, ("type", "value"), "scalar constant")
        item = data["value"]
        if tag == "bool"
            item isa Bool || throw(ArgumentError("Boolean constant has the wrong type"))
            return item
        elseif tag == "int32"
            item isa Int64 && typemin(Int32) <= item <= typemax(Int32) ||
                throw(ArgumentError("invalid Int32 constant"))
            return Int32(item)
        elseif tag == "int64"
            item isa Int64 || throw(ArgumentError("Int64 constant has the wrong type"))
            return item
        elseif tag == "float64"
            item isa Float64 && isfinite(item) ||
                throw(ArgumentError("Float64 constant must be finite"))
            return item
        elseif tag == "string"
            return _record_string(item, "string constant")
        end
        return Symbol(_record_string(item, "symbol constant"))
    end
    throw(ArgumentError("unsupported composition constant type: $tag"))
end

function _record_typed_vector(items, ::Type{T}) where {T}
    for item in items
        _record_check_constant_type(item, T)
    end
    result = Vector{T}(undef, length(items))
    for index in eachindex(items)
        result[index] = items[index]
    end
    return result
end

function _record_check_constant_type(value, ::Type{T}) where {T}
    T === Any && return nothing
    typeof(value) === T ||
        throw(ArgumentError("constant value does not match its declared type"))
    return nothing
end
