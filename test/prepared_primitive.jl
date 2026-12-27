using Test
using CompositionalNetworks

function _prepared_test_allocations(f, x)
    f(x)
    return @allocated f(x)
end

_prepared_test_inferred(f, x) = @inferred f(x)

function _prepared_test_with_relation(decoded, relation)
    CN = CompositionalNetworks
    nodes = map(decoded.ir.nodes) do node
        operands = node.operation === :compare ?
                   (node.operands[1], node.operands[2], relation) : node.operands
        CN.CompositionPrimitive(node.name, node.operation, operands)
    end
    ir = CN._checked_primitive_ir(Val(:wired_graph), nodes, Symbol[])
    return CN.DecodedPrimitiveICN{:wired_graph}(ir, Dict{Symbol, Any}())
end

function _prepared_test_benchmark(prepared, reference, x)
    prepared(x)
    reference(x)
    prepared_seconds = @elapsed for _ in 1:200
        prepared(x)
    end
    reference_seconds = @elapsed for _ in 1:200
        reference(x)
    end
    return (; prepared_seconds, reference_seconds,
        allocations = _prepared_test_allocations(prepared, x))
end

@testset "Prepared primitive pair compositions" begin
    CN = CompositionalNetworks
    slots = ((:all_index_pairs,), (:first_indices,), (:second_indices,),
        (:gather,), (:gather,), (:compare,), (:reduce_boolean_score,))
    candidates = CN.primitive_wiring_candidates((;), slots; max_candidates = 5000)
    @test !isempty(candidates)
    assignments = [collect(row) for row in Iterators.product(fill(1:3, 3)...)]
    inputs = Any[Int[], [1], [1, 1], [1, 2], [2, 1], [1, 2, 3], [1, 1, 2],
        [3, 2, 1], [1.0, 2.0, 1.0], [1//1, 2//1, 1//1]]
    append!(inputs, assignments)

    @testset "all candidates, operand orders and scripts" begin
        for candidate in candidates
            prepared = prepare_primitive(candidate)
            @test prepared !== candidate
            @test prepared isa Function
            @test isconcretetype(typeof(prepared))
            for x in inputs
                @test isequal(prepared(x), candidate(x))
            end
            @test _prepared_test_allocations(prepared, [1, 2, 1]) == 0
        end
    end

    @testset "learned witness, inference and benchmark" begin
        witness_index = findfirst(candidates) do candidate
            all(x -> iszero(candidate(x)) == allunique(x), assignments)
        end
        @test !isnothing(witness_index)
        if !isnothing(witness_index)
            witness = candidates[witness_index]
            prepared = prepare_primitive(witness)
            heldout = [collect(row) for row in Iterators.product(fill(4:6, 3)...)]
            for x in heldout
                @test prepared(x) == witness(x)
                @test iszero(prepared(x)) == allunique(x)
            end
            @test _prepared_test_inferred(prepared, [1, 2, 1]) == witness([1, 2, 1])
            benchmark = _prepared_test_benchmark(prepared, witness, [1, 2, 1])
            @test benchmark.allocations == 0
            @test isfinite(benchmark.prepared_seconds)
            @test isfinite(benchmark.reference_seconds)
        end
    end

    @testset "captured scripts and eager relation order" begin
        full_index = findfirst(candidate -> length(candidate.ir.nodes) == 7, candidates)
        @test !isnothing(full_index)
        if !isnothing(full_index)
            base = candidates[full_index]
            captured = 4
            script = (left, right) -> left + right <= captured
            scripted = _prepared_test_with_relation(base, script)
            prepared = prepare_primitive(scripted)
            @test prepared !== scripted
            for x in (Int[], [1], [1, 2, 1], [3, 2, 1], [1, 2, 3, 4])
                @test prepared(x) == scripted(x)
            end
            @test _prepared_test_allocations(prepared, [1, 2, 1]) == 0

            reference_log = Tuple{Int, Int}[]
            prepared_log = Tuple{Int, Int}[]
            reference = _prepared_test_with_relation(base,
                (left, right) -> (push!(reference_log, (left, right)); left <= right))
            scripted = _prepared_test_with_relation(base,
                (left, right) -> (push!(prepared_log, (left, right)); left <= right))
            prepared = prepare_primitive(scripted)
            x = [3, 1, 2, 1]
            @test prepared(x) == reference(x)
            @test prepared_log == reference_log
        end
    end

    @testset "unsupported graphs retain the decoded object" begin
        nodes = CN.CompositionPrimitive[
            CN.CompositionPrimitive(:total, :exact_numeric_sum, (CN.InputReference(),)),
            CN.CompositionPrimitive(:result, :scalar_violation, (:total, 0, (==)))
        ]
        ir = CN._checked_primitive_ir(Val(:wired_graph), nodes, Symbol[])
        decoded = CN.DecodedPrimitiveICN{:wired_graph}(ir, Dict{Symbol, Any}())
        @test prepare_primitive(decoded) === decoded

        values = CN.ParameterReference(:values)
        nodes = CN.CompositionPrimitive[
            CN.CompositionPrimitive(:comparison, :compare,
                (CN.InputReference(), values, (==))),
            CN.CompositionPrimitive(:result, :reduce_boolean_score,
                (:comparison, Val(:all)))
        ]
        ir = CN._checked_primitive_ir(Val(:wired_graph), nodes, [:values];
            sources = Dict(values => CN._INPUT_PORT))
        decoded = CN.DecodedPrimitiveICN{:wired_graph}(ir, Dict{Symbol, Any}())
        @test prepare_primitive(decoded) === decoded
    end

    @testset "public documentation" begin
        documentation = string(@doc prepare_primitive)
        @test occursin("prepare_primitive", documentation)
        @test occursin("allocates no", documentation)
        @test occursin("unsupported", lowercase(documentation))
    end
end

@testset "Mixed signatures with and without event operators" begin
    CN = CompositionalNetworks
    parameters = (; a = [2 3 5; 4 1 1], b = 5, v = [1, -1, 2])
    @test !CN.event_signature_supported(parameters)
    network = CN.learnable_atomic_composition(parameters)
    @test network.choices.route == (:scoped, :aggregate, :local)
    @test CN.event_signature_supported((; parameters..., op = (<=)))
end
