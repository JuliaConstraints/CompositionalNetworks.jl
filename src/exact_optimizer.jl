"""
    JuMPExactOptimizer(optimizer_factory; kwargs...)

Complete ICN structure optimizer backed by a JuMP MILP solver. The MILP master
enforces layer cardinalities and enumerates structurally valid weight vectors in
increasing regularization order. ICN outputs remain generic Julia functions and
are evaluated outside the master; a no-good cut then removes each candidate.

`telemetry[:exact]` certifies the regularized objective after exhaustion or
when the incumbent meets a proven master lower bound. Integer, rational and
floating-point metrics are compared by their exact represented values plus the
rational structure cost. Other real metrics are ranked after conversion to
`Float64` and withhold that certificate. `:best_objective` remains a
floating-point summary.

`telemetry[:returned_training_error]` records the raw loss of the returned
network. `:returned_training_error_optimality_proven` certifies that loss when
the minimum raw loss is proven and attained by the returned network.
"""
struct JuMPExactOptimizer <: AbstractOptimizer
    optimizer_factory::Any
    time_limit::Float64
    max_candidates::Int
    enumerate_training_exact::Bool
    silent::Bool
    attributes::Vector{Pair{Any, Any}}
    telemetry::Dict{Symbol, Any}
end

function JuMPExactOptimizer(
        optimizer_factory;
        time_limit = Inf,
        max_candidates = typemax(Int),
        enumerate_training_exact = false,
        silent = true,
        attributes = Pair[],
        telemetry = Dict{Symbol, Any}()
)
    limit = Float64(time_limit)
    (isinf(limit) || limit >= 0) ||
        throw(ArgumentError("time_limit must be non-negative or Inf"))
    max_candidates > 0 || throw(ArgumentError("max_candidates must be positive"))
    optimizer_attributes = Pair{Any, Any}[Pair{Any, Any}(first(attribute), last(attribute))
                                          for attribute in attributes]
    return JuMPExactOptimizer(
        optimizer_factory,
        limit,
        Int(max_candidates),
        Bool(enumerate_training_exact),
        Bool(silent),
        optimizer_attributes,
        telemetry
    )
end

@testitem "Exact ICN optimizers resolve tied structural costs" tags=[:extension] default_imports=false begin
    import CompositionalNetworks as CN
    import ConstraintDomains: domain
    import HiGHS
    import JuMP
    import Test: @test

    function subset(layer, names)
        expressions = map(names) do name
            expression = deepcopy(layer.fnexprs[findfirst(==(name), keys(layer.fn))])
            filter!(kw -> !(kw isa Expr && kw.head === :(...)), expression.kwargs)
            return CN.codegen_ast(expression)
        end
        return CN.LayerCore(layer.name, layer.mutex, layer.argtype, NamedTuple{names}(expressions))
    end

    layers = [subset(CN.Transformation, (:id,)), subset(CN.Arithmetic, (:sum,)),
        subset(CN.Aggregation, (:sum, :count_elements)),
        subset(CN.Comparison, (:id, :condition_residual))]
    domains = fill(domain(1:2), 2)
    all_different(values; kwargs...) = allunique(values)
    tied = (Bool[1, 1, 1, 0, 0, 1], Bool[1, 1, 0, 1, 1, 0])
    # Test both labelings of the tied master solutions to avoid depending on
    # which one HiGHS visits first.
    positive_losses = (1e-15, 1e-30, big(1) // big(10)^400)
    for (zero_weights, positive_weights) in (tied, reverse(tied)),
        positive_loss in positive_losses,
        optimizer in (CN.JuMPExactOptimizer(HiGHS.Optimizer),
            CN.StructuralEnumerationOptimizer(; enumerate_training_exact = true))

        network = CN.ICN(; layers, parameters = [:op, :val])
        function metric(candidate, args...; kwargs...)
            candidate.weights == zero_weights && return 0.0
            return candidate.weights == positive_weights ? positive_loss : 1.0
        end
        learned, valid = CN.explore_learn(domains, all_different, optimizer;
            icn = network, metric_function = metric, op = (==), val = 1)
        @test valid
        @test learned.weights == zero_weights
        @test optimizer.telemetry[:exact]
        @test optimizer.telemetry[:returned_training_error_optimality_proven]
    end
end

@testitem "JuMP exact optimizer proves and reports ICN learning results" tags=[:extension] default_imports=false begin
    import CompositionalNetworks as CN
    import ConstraintDomains: domain
    import HiGHS
    import JuMP
    import Test: @test

    all_different(values) = allunique(values)
    domains=[domain(1:3) for _ in 1:3]
    network=CN.ICN(parameters = [:dom_size, :numvars])
    optimizer=CN.JuMPExactOptimizer(
        HiGHS.Optimizer;
        max_candidates = 5_000,
        silent = true
    )

    learned=CN.explore_learn(
        domains,
        all_different,
        optimizer;
        icn = network,
        metric_function = CN.hamming
    )

    @test last(learned)
    @test optimizer.telemetry[:exact]
    @test optimizer.telemetry[:best_training_error] == 0
    @test optimizer.telemetry[:minimum_training_error_seen] == 0
    @test optimizer.telemetry[:training_error_optimality_proven]
    @test optimizer.telemetry[:returned_training_error] == 0
    @test optimizer.telemetry[:returned_training_error_optimality_proven]
    @test optimizer.telemetry[:candidates_evaluated] <= 5_000
    @test CN.check_weights_validity(first(learned), first(learned).weights)

    extension=Base.get_extension(CN, :JuMPExactExt)
    coefficients=extension._tie_break_coefficients(first(learned))
    candidate=BitVector(first(learned).weights)
    candidate[1:2].=true
    @test CN.apply!(first(learned), candidate)
    @test sum(coefficients .* candidate) ≈
          CN.weights_bias(candidate) + CN.regularization(first(learned))

    limited=CN.JuMPExactOptimizer(
        HiGHS.Optimizer;
        max_candidates = 1,
        silent = true
    )
    CN.explore_learn(
        domains,
        all_different,
        limited;
        icn = CN.ICN(parameters = [:dom_size, :numvars]),
        metric_function = CN.hamming
    )
    @test limited.telemetry[:candidates_evaluated] == 1
    @test !limited.telemetry[:exact]
    @test limited.telemetry[:termination_reason] == :candidate_limit
    @test limited.telemetry[:training_error_optimality_proven] ==
          iszero(limited.telemetry[:minimum_training_error_seen])

    tiny = big(1) // big(10)^400
    _, tiny_valid = CN.explore_learn(
        domains, all_different, limited;
        icn = CN.ICN(parameters = [:dom_size, :numvars]),
        metric_function = (args...; kwargs...) -> tiny
    )
    @test !tiny_valid
    @test limited.telemetry[:termination_reason] === :candidate_limit
    @test limited.telemetry[:minimum_training_error_seen] == tiny
    @test !limited.telemetry[:training_error_optimality_proven]
    @test limited.telemetry[:returned_training_error] == tiny
    @test !limited.telemetry[:returned_training_error_optimality_proven]
end
