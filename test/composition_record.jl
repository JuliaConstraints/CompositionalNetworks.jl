using CompositionalNetworks
using Test
using TOML

function _record_select_operations!(network, operations)
    fill!(network.weights.parent, false)
    offset = 0
    for (layer, operation) in zip(network.layers, operations)
        names = collect(keys(layer.fn))
        network.weights.parent[offset + only(findall(==(operation), names))] = true
        offset += length(names)
    end
    @test check_weights_validity(network, network.weights)
    return network
end

function _record_test_network(constants = Dict{Symbol, Any}(); filtered = false)
    network = ICN(;
        parameters = [:dom_size, :numvars, :val],
        parameter_values = filtered ? (; val = [0, 1]) : (; val = 0),
        constants = constants
    )
    return _record_select_operations!(
        network, (:count_equal_left, :sum, :count_positive, :id)
    )
end

@testset "Composition records round-trip through TOML" begin
    constants = Dict{Symbol, Any}(
        :integer => Int64(4),
        :small => typemin(Int32),
        :small_vector => Int32[0, typemax(Int32)],
        :float => 2.5,
        :bool => true,
        :string => "x",
        :symbol => :foo,
        :nothing => nothing,
        :vector => Int64[1, 2],
        :empty_vector => Int64[],
        :any_vector => Any[1, "two", :three],
        :tuple => (1, "two"),
        :namedtuple => (a = 1, b = "x"),
        :dict => Dict{Symbol, Int64}(:a => 1, :b => 2),
        :empty_dict => Dict(),
        :nested => Dict{String, Any}("x" => Int64[1, 2])
    )
    network = _record_test_network(constants; filtered = true)
    compiled = composition(network; name = :record_roundtrip_test)
    record = composition_record(compiled)
    @test record isa Dict{String, Any}
    @test record["version"] == 1

    restored = restore_composition(TOML.parse(sprint(io -> TOML.print(io, record))))
    @test restored isa Composition
    @test composition_record(restored) == record
    @test isequal(restored.network.constants, constants)
    @test restored.network.constants[:small] === typemin(Int32)
    @test restored.network.constants[:small_vector] isa Vector{Int32}
    @test symbols(restored; simplified = false) == symbols(compiled; simplified = false)
    @test composition_workspace_requirements(restored, 4) ==
          composition_workspace_requirements(compiled, 4)
    @test collect(parentindices(restored.network.weights)[1]) ==
          collect(parentindices(network.weights)[1])
    for values in ([1, 2, 1], [1, 2, 3], [2, 2, 2])
        @test Base.invokelatest(restored, values; val = 0, dom_size = 3, numvars = 3) ==
              Base.invokelatest(compiled, values; val = 0, dom_size = 3, numvars = 3)
    end
end

@testset "Composition records refuse unsupported or inconsistent data" begin
    network = _record_test_network()
    compiled = composition(network; name = :record_validation_test)
    record = composition_record(compiled)

    @test_throws ArgumentError composition_record(Composition(identity, [[:id]]))
    manual = Composition(
        identity, composition_ir(network), network,
        Dict{Tuple{Symbol, String, Bool}, String}()
    )
    @test_throws ArgumentError composition_record(manual)
    opaque_network = _record_test_network(Dict{Symbol, Any}(:callback => identity))
    @test_throws ArgumentError composition_record(composition(opaque_network))

    custom_layer = LayerCore(
        :Transformation, true, Transformation.argtype, (id = :((x) -> x),)
    )
    custom_network = ICN(;
        parameters = [:dom_size, :numvars, :val],
        layers = [custom_layer, Arithmetic, Aggregation, Comparison],
        connection = UInt32[1, 2, 3, 4]
    )
    _record_select_operations!(custom_network, (:id, :sum, :count_positive, :id))
    custom_compiled = Composition(
        identity, composition_ir(custom_network), custom_network,
        Dict{Tuple{Symbol, String, Bool}, String}()
    )
    @test_throws ArgumentError composition_record(custom_compiled)

    bad = deepcopy(record)
    bad["version"] = 2
    @test_throws ArgumentError restore_composition(bad)
    bad = deepcopy(record)
    bad["layers"][1]["name"] = "Unknown"
    @test_throws ArgumentError restore_composition(bad)
    bad = deepcopy(record)
    bad["layers"][1]["operations"] = ["unknown"]
    @test_throws ArgumentError restore_composition(bad)
    bad = deepcopy(record)
    bad["weight_indices"][1] = 0
    @test_throws ArgumentError restore_composition(bad)
    bad = deepcopy(record)
    bad["parameters"] = [first(bad["parameters"]), first(bad["parameters"])]
    @test_throws ArgumentError restore_composition(bad)
    bad = deepcopy(record)
    bad["parameters"] = String[]
    @test_throws ArgumentError restore_composition(bad)
    bad = deepcopy(record)
    bad["connection"][1] = -1
    @test_throws ArgumentError restore_composition(bad)
    bad = deepcopy(record)
    bad["constants"] = Dict{String, Any}()
    @test_throws ArgumentError restore_composition(bad)
    bad = deepcopy(record)
    bad["extra"] = true
    @test_throws ArgumentError restore_composition(bad)
    bad = deepcopy(record)
    bad["weights"] = falses(length(bad["weights"]))
    for layer in bad["layers"]
        layer["operations"] = String[]
    end
    @test_throws ArgumentError restore_composition(bad)
end

@testset "Penalty-named ICN reductions retain their behavior" begin
    penalty_function = identity
    @test reduce_icn_outputs(penalty_function, [0.0, 2.0], :forall_sum) == 2.0
    @test icn_zero_set(penalty_function, [0.0, 1.0], :exists_min)
end
