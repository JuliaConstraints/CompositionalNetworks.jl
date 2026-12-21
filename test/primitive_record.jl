using Test, TOML
using CompositionalNetworks

@testset "Primitive ICN records" begin
    CN = CompositionalNetworks
    roundtrip = function (decoded)
        record = CN.composition_record(decoded)
        @test record["format"] == "primitive-icn"
        @test record["version"] == 1
        text = sprint(io -> TOML.print(io, record; sorted = true))
        parsed = TOML.parse(text)
        @test parsed == record
        restored = CN._restore_primitive(parsed)
        @test restored isa CN.DecodedPrimitiveICN{:wired_graph}
        @test CN.canonical_key(restored) == CN.canonical_key(decoded)
        @test restored.constants == decoded.constants
        return restored
    end

    slots = ((:all_index_pairs,), (:first_indices,), (:second_indices,),
        (:gather,), (:gather,), (:compare,), (:reduce_boolean_score,))
    candidates = CN.primitive_wiring_candidates((;), slots; max_candidates = 5000)
    @test !isempty(candidates)
    samples = ([1, 2, 3], [1, 1, 2], [3, 2, 1])
    for candidate in candidates
        restored = roundtrip(candidate)
        for x in samples
            @test restored(x) == candidate(x)
        end
    end

    assignments = [collect(row) for row in Iterators.product(fill(1:3, 3)...)]
    witness_index = findfirst(candidates) do candidate
        all(x -> iszero(candidate(x)) == allunique(x), assignments)
    end
    @test !isnothing(witness_index)
    if !isnothing(witness_index)
        witness = candidates[witness_index]
        restored = roundtrip(witness)
        @test all(x -> iszero(restored(x)) == allunique(x), assignments)
    end

    @testset "defaults, parameters and input indices" begin
        values = CN.ParameterReference(:values)
        nodes = CN.CompositionPrimitive[
            CN.CompositionPrimitive(:comparison, :compare,
                (CN.InputReference(), values, (==))),
            CN.CompositionPrimitive(:result, :reduce_boolean_score,
                (:comparison, Val(:all))),
        ]
        ir = CN._checked_primitive_ir(Val(:wired_graph), nodes, [:values];
            sources = Dict(values => CN._INPUT_PORT))
        decoded = CN.DecodedPrimitiveICN(ir, Dict{Symbol,Any}(:values => [1, 2, 3]))
        restored = roundtrip(decoded)
        @test restored([1, 2, 3]) == decoded([1, 2, 3])
        @test restored([1, 9, 3]) == decoded([1, 9, 3])
        @test restored([1, 9, 3]; values = [1, 9, 3]) ==
              decoded([1, 9, 3]; values = [1, 9, 3])

        for indices in ((), (1:2,), (1:2:3,), ([1, 3],), (:,))
            input = CN.InputReference(indices...)
            nodes = CN.CompositionPrimitive[
                CN.CompositionPrimitive(:total, :exact_numeric_sum, (input,)),
                CN.CompositionPrimitive(:result, :scalar_violation, (:total, 0, (==))),
            ]
            ir = CN._checked_primitive_ir(Val(:wired_graph), nodes, Symbol[])
            decoded = CN.DecodedPrimitiveICN(ir, Dict{Symbol,Any}())
            restored = roundtrip(decoded)
            @test restored.ir.nodes[1].operands[1].indices == indices
            @test restored([1, 2, 3]) == decoded([1, 2, 3])
        end
    end

    @testset "validation" begin
        valid = CN.composition_record(first(candidates))
        bad = deepcopy(valid)
        bad["format"] = "other"
        @test_throws ArgumentError CN._restore_primitive(bad)
        bad = deepcopy(valid)
        bad["version"] = 2
        @test_throws ArgumentError CN._restore_primitive(bad)
        bad = deepcopy(valid)
        bad["unexpected"] = true
        @test_throws ArgumentError CN._restore_primitive(bad)
        bad = deepcopy(valid)
        bad["parameters"] = ["duplicate", "duplicate"]
        @test_throws ArgumentError CN._restore_primitive(bad)
        bad = deepcopy(valid)
        bad["nodes"] = []
        @test_throws ArgumentError CN._restore_primitive(bad)
        bad = deepcopy(valid)
        bad["nodes"][1]["operation"] = "not_an_operation"
        @test_throws ArgumentError CN._restore_primitive(bad)
        bad = deepcopy(valid)
        bad["nodes"][1]["operands"][1] = Dict{String,Any}(
            "type" => "node", "name" => "missing",
        )
        @test_throws ArgumentError CN._restore_primitive(bad)
        bad = deepcopy(valid)
        bad["nodes"][1]["operands"][1] = Dict{String,Any}(
            "type" => "operator", "name" => "not_an_operator",
        )
        @test_throws ArgumentError CN._restore_primitive(bad)
        bad = deepcopy(valid)
        bad["nodes"][2]["name"] = bad["nodes"][1]["name"]
        @test_throws ArgumentError CN._restore_primitive(bad)
    end
end
