"""
    AbstractOptimizer

Base configuration type for ICN weight-learning backends. Implement `optimize!`
for the network/configuration/metric combination; optional extensions provide
genetic, local-search, and JuMP exact backends.
"""
abstract type AbstractOptimizer end

"""
    optimize!(icn, configurations, metric_function, optimizer_config; parameters...)

Learn network weights using a concrete backend. The unspecialized fallback
throws `"No backend loaded"`; load the extension required by the optimizer
configuration. Concrete backends mutate weights and telemetry and return
`network => training_validity`; their documented termination/exactness differs.
"""
function optimize!(icn, configurations, metric_function, optimizer_config; parameters...)
    return error("No backend loaded")
end

function _tie_break_coefficients(icn::AbstractICN)
    count = length(icn.weights)
    count > 0 || throw(ArgumentError("an ICN must contain at least one weight"))
    denominator = big(count)^4
    coefficients = [index // denominator for index in 1:count]
    non_mutex_count = sum(
        icn.weightlen[index] for index in eachindex(icn.layers) if !icn.layers[index].mutex;
        init = 0
    )
    activation = 1 // (non_mutex_count + 1)
    offset = 1
    for (index, layer) in enumerate(icn.layers)
        range = offset:(offset + icn.weightlen[index] - 1)
        if !layer.mutex
            coefficients[range] .+= activation
        end
        offset = last(range) + 1
    end
    return coefficients
end

_exact_training_metric(error) = error isa Union{Integer, Rational, AbstractFloat}

"""
Exhaustively enumerate structurally valid ICNs without a solver master.

This backend is intended for small grammar slices. It enumerates the Cartesian
choices of mutex layers and non-empty subsets of non-mutex layers, stopping at
the first zero of a non-negative learning metric unless
`enumerate_training_exact=true`. `telemetry[:exact]` certifies the regularized
objective only after exhausting the configured grammar slice, including any
`max_selected_per_nonmutex` restriction, with loss scores representable as
exact rationals. The displayed objective remains a `Float64`.

`telemetry[:training_error_optimality_proven]` certifies the minimum raw
training loss observed during the search. Read `:returned_training_error`
and `:returned_training_error_optimality_proven` for the network selected by
the regularized objective.
"""
struct StructuralEnumerationOptimizer <: AbstractOptimizer
    time_limit::Float64
    max_candidates::Int
    max_selected_per_nonmutex::Int
    enumerate_training_exact::Bool
    telemetry::Dict{Symbol, Any}
end

function StructuralEnumerationOptimizer(;
        time_limit = Inf,
        max_candidates = typemax(Int),
        max_selected_per_nonmutex = typemax(Int),
        enumerate_training_exact = false,
        telemetry = Dict{Symbol, Any}()
)
    limit = Float64(time_limit)
    (isinf(limit) || limit >= 0) || throw(ArgumentError(
        "time_limit must be non-negative or Inf"
    ))
    max_candidates > 0 || throw(ArgumentError("max_candidates must be positive"))
    max_selected_per_nonmutex > 0 || throw(ArgumentError(
        "max_selected_per_nonmutex must be positive"
    ))
    return StructuralEnumerationOptimizer(
        limit,
        Int(max_candidates),
        Int(max_selected_per_nonmutex),
        Bool(enumerate_training_exact),
        telemetry
    )
end

"""
    visit_structural_weights(visit, icn; max_selected_per_nonmutex=typemax(Int))

Visit compact weight vectors with one choice per mutex block and nonempty
subsets of other blocks, in increasing subset size and position order. The
callback receives a read-only borrowed buffer and returns `true` to continue.
The return value is `true` if enumeration ran to exhaustion. Check
`check_weights_validity` for topology-specific validity. Copy any weights that
outlive the callback. The template is left untouched.
"""
function visit_structural_weights(visit, icn::AbstractICN;
        max_selected_per_nonmutex::Integer = typemax(Int))
    max_selected_per_nonmutex > 0 || throw(ArgumentError(
        "max_selected_per_nonmutex must be positive"
    ))
    candidate = falses(length(icn.weights))
    offsets = cumsum(vcat(1, icn.weightlen))

    function choose_subset!(layer_index, start, count, remaining, next_position)
        iszero(remaining) && return visit_layer!(layer_index + 1)
        for position in next_position:(count - remaining + 1)
            bit = start + position - 1
            candidate[bit] = true
            continued = choose_subset!(
                layer_index, start, count, remaining - 1, position + 1)
            candidate[bit] = false
            continued || return false
        end
        return true
    end

    function visit_layer!(layer_index)
        layer_index > length(icn.layers) && return visit(candidate)::Bool
        count = icn.weightlen[layer_index]
        limit = icn.layers[layer_index].mutex ? min(1, count) :
                min(count, max_selected_per_nonmutex)
        for selected in 1:limit
            choose_subset!(layer_index, offsets[layer_index], count, selected, 1) ||
                return false
        end
        return true
    end

    return visit_layer!(1)
end

function optimize!(
        icn::AbstractICN,
        configurations::Configurations,
        metric_function::Union{Function, Vector{Function}},
        optimizer::StructuralEnumerationOptimizer;
        candidate_observer = nothing,
        parameters...
)
    started_at = time()
    deadline = isfinite(optimizer.time_limit) ? started_at + optimizer.time_limit : Inf
    solution_vector = [configuration.x for configuration in solutions(configurations)]
    isempty(solution_vector) && throw(ArgumentError(
        "structural enumeration requires at least one solution"
    ))
    best_weights = nothing
    best_training_error = Inf
    best_raw_training_error = Inf
    minimum_training_error_seen = Inf
    best_objective = Inf
    best_exact_objective = Inf
    scores_exact = true
    coefficients = _tie_break_coefficients(icn)
    candidates_evaluated = 0
    structurally_incompatible = 0
    termination_reason = :exhausted

    function evaluate_candidate!(candidate)
        if candidates_evaluated >= optimizer.max_candidates
            termination_reason = :candidate_limit
            return false
        elseif time() >= deadline
            termination_reason = :time_limit
            return false
        end
        structural_valid = apply!(icn, candidate)
        if !structural_valid
            candidates_evaluated += 1
            structurally_incompatible += 1
            isnothing(candidate_observer) || candidate_observer((;
                weights = copy(candidate),
                structural_valid = false,
                training_error = Inf,
                objective = Inf
            ))
            return true
        end
        raw_error = training_metric_error(
            icn,
            configurations,
            solution_vector,
            metric_function;
            weights_validity = true,
            parameters...
        )
        training_error = Float64(raw_error)
        isfinite(training_error) && raw_error >= 0 || throw(ArgumentError(
            "structural enumeration requires a finite non-negative metric"
        ))
        objective = training_error + weights_bias(candidate) + regularization(icn)
        exact_metric = _exact_training_metric(raw_error)
        scores_exact &= exact_metric
        structural_cost = sum(
            coefficients[i] for i in eachindex(candidate) if candidate[i]; init = 0)
        exact_objective = Rational{BigInt}(exact_metric ? raw_error : training_error) +
                          structural_cost
        if raw_error < minimum_training_error_seen
            minimum_training_error_seen = raw_error
        end
        candidates_evaluated += 1
        isnothing(candidate_observer) || candidate_observer((;
            weights = copy(candidate),
            structural_valid = true,
            training_error,
            objective
        ))
        if exact_objective < best_exact_objective
            best_weights = copy(candidate)
            best_training_error = training_error
            best_raw_training_error = raw_error
            best_objective = objective
            best_exact_objective = exact_objective
        end
        if iszero(raw_error) && !optimizer.enumerate_training_exact
            termination_reason = :zero_error
            return false
        end
        return true
    end

    visit_structural_weights(evaluate_candidate!, icn;
        optimizer.max_selected_per_nonmutex)
    isnothing(best_weights) && error(
        "structural enumeration did not evaluate a candidate " *
        "(termination: $termination_reason)",
    )
    structural_valid = apply!(icn, best_weights)
    validity = structural_valid && iszero(best_raw_training_error)
    empty!(optimizer.telemetry)
    optimizer.telemetry[:backend] = :structural_enumeration
    optimizer.telemetry[:candidates_evaluated] = candidates_evaluated
    optimizer.telemetry[:structurally_incompatible] = structurally_incompatible
    optimizer.telemetry[:time_limit] = optimizer.time_limit
    optimizer.telemetry[:time_limit_reached] = termination_reason === :time_limit
    optimizer.telemetry[:max_candidates] = optimizer.max_candidates
    optimizer.telemetry[:candidate_limit_reached] = termination_reason === :candidate_limit
    optimizer.telemetry[:max_selected_per_nonmutex] = optimizer.max_selected_per_nonmutex
    optimizer.telemetry[:enumerate_training_exact] = optimizer.enumerate_training_exact
    optimizer.telemetry[:best_training_error] = best_training_error
    optimizer.telemetry[:minimum_training_error_seen] = minimum_training_error_seen
    optimizer.telemetry[:training_error_optimality_proven] = termination_reason ===
                                                             :exhausted ||
                                                             iszero(minimum_training_error_seen)
    optimizer.telemetry[:returned_training_error] = best_raw_training_error
    optimizer.telemetry[:returned_training_error_optimality_proven] = structural_valid &&
                                                                      optimizer.telemetry[:training_error_optimality_proven] &&
                                                                      best_raw_training_error ==
                                                                      minimum_training_error_seen
    optimizer.telemetry[:best_objective] = best_objective
    optimizer.telemetry[:exact] = scores_exact && termination_reason === :exhausted
    optimizer.telemetry[:termination_reason] = termination_reason
    optimizer.telemetry[:elapsed_seconds] = time() - started_at
    return icn => validity
end

"""
    training_metric_error(icn, configurations, solution_vector, metric_function;
        weights_validity, parameters...)

Call one learning metric or return the minimum score among a supplied collection
of metrics, forwarding the explicit validity flag and parameters. Metrics are
not summed. Empty collections, callback errors, and nonnumeric results propagate
to the consuming optimizer; this helper does not validate nonnegativity.
"""
function training_metric_error(
        icn,
        configurations,
        solution_vector,
        metric_function;
        weights_validity::Bool,
        parameters...
)
    if metric_function isa Function
        return metric_function(
            icn,
            configurations,
            solution_vector;
            weights_validity,
            parameters...
        )
    end
    return minimum(metric_function) do metric
        return metric(
            icn,
            configurations,
            solution_vector;
            weights_validity,
            parameters...
        )
    end
end

"""
    training_metric_valid(args...; weights_validity, parameters...)

Return true only for structurally valid weights and exactly zero training metric.
Short-circuit invalid weights before evaluating any metric callback.
"""
function training_metric_valid(args...; weights_validity::Bool, parameters...)
    return weights_validity && iszero(training_metric_error(
        args...; weights_validity, parameters...))
end

# SECTION - GeneticOptimizer Extension
"""
    GeneticOptimizer(global_iter, local_iter, memoize, pop_size, sampler)
    GeneticOptimizer(global_iter, local_iter, memoize, pop_size, sampler,
        time_limit, telemetry)

Evolutionary-extension configuration for global/local generation counts, optional
memoization, population size, sampling callback, time limit, and mutable telemetry.
The five-argument constructor uses no time limit and a fresh telemetry dictionary.
These data constructors do not validate budgets; load `Evolutionary` for the
learning implementation. Backend search mutates the telemetry dictionary.
"""
struct GeneticOptimizer <: AbstractOptimizer
    global_iter::Int
    local_iter::Int
    memoize::Bool
    pop_size::Int
    sampler::Union{Nothing, Function}
    time_limit::Float64
    telemetry::Dict{Symbol, Any}
end

function GeneticOptimizer(global_iter, local_iter, memoize, pop_size, sampler)
    return GeneticOptimizer(
        global_iter, local_iter, memoize, pop_size, sampler, Inf, Dict{Symbol, Any}())
end

@testitem "Genetic learning exposes evaluated candidates without changing its return API" tags=[:extension] default_imports=false begin
    import CompositionalNetworks as CN
    import ConstraintDomains: domain
    import Evolutionary
    import Test: @test

    network = CN.ICN(
        parameters = [:dom_size, :numvars],
        layers = [CN.Transformation, CN.Arithmetic, CN.Aggregation, CN.Comparison],
        connection = UInt32[1, 2, 3, 4]
    )
    observed = NamedTuple[]
    result = CN.explore_learn(
        [domain(1:2), domain(1:2)],
        values -> values[1] == values[2],
        CN.GeneticOptimizer(2, 1, false, 4, nothing);
        icn = network,
        metric_function = CN.hamming,
        candidate_observer = candidate -> push!(observed, candidate)
    )
    @test result isa Pair
    @test length(observed) >= 2
    @test all(candidate -> candidate.weights isa BitVector, observed)
    @test all(candidate -> !isnan(candidate.objective), observed)
end

@testitem "GeneticOptimizer" tags=[:extension] default_imports=false begin
    import CompositionalNetworks:
                                  Transformation, Arithmetic, Aggregation, Comparison, ICN,
                                  SimpleFilter
    import CompositionalNetworks: GeneticOptimizer, explore_learn, generate_configurations
    import CompositionalNetworks: check_weights_validity, hamming, solutions
    import ConstraintDomains: domain
    import Evolutionary
    import Test: @test

    test_icn = ICN(;
        parameters = [:dom_size, :numvars, :val],
        layers = [Transformation, Arithmetic, Aggregation, Comparison],
        connection = [1, 2, 3, 4]
    )

    function allunique_val(x; val)
        for i in 1:(length(x) - 1)
            for j in (i + 1):length(x)
                if x[i] == x[j]
                    if x[i] != val
                        return false
                    end
                end
            end
        end
        return true
    end

    function allunique_vals(x; vals)
        for i in 1:(length(x) - 1)
            for j in (i + 1):length(x)
                if x[i] == x[j]
                    if !(x[i] in vals)
                        return false
                    end
                end
            end
        end
        return true
    end

    domains = [domain([1, 2, 3, 4]) for _ in 1:4]
    optimizer = GeneticOptimizer(1, 2, false, 8, nothing)
    function reported_validity_is_exact(result, concept; parameters...)
        network, reported = result
        configurations = generate_configurations(concept, domains; parameters...)
        solution_vector = [configuration.x for configuration in solutions(configurations)]
        structural = check_weights_validity(network, network.weights)
        exact = structural && iszero(
            hamming(
            network,
            configurations,
            solution_vector;
            weights_validity = structural,
            network.constants...,
            parameters...
        ),
        )
        return reported == exact
    end

    learned_val = explore_learn(
        domains,
        allunique_val,
        optimizer,
        icn = test_icn,
        val = 3
    )
    @test reported_validity_is_exact(learned_val, allunique_val; val = 3)

    new_test_icn = ICN(;
        parameters = [:dom_size, :numvars, :vals],
        layers = [SimpleFilter, Transformation, Arithmetic, Aggregation, Comparison],
        connection = [1, 2, 3, 4, 5]
    )

    learned_vals = explore_learn(
        domains,
        allunique_vals,
        optimizer,
        icn = new_test_icn,
        vals = [3, 4]
    )
    @test reported_validity_is_exact(learned_vals, allunique_vals; vals = [3, 4])
end

# SECTION - CBLSOptimizer Extension
"""
    LocalSearchOptimizer(options[, strategy_builder])
    LocalSearchOptimizer(options, strategy_builder, telemetry)

LocalSearchSolvers-extension learning configuration retaining solver options and
an optional strategy-builder callback. Convenience constructors allocate fresh
telemetry. They do not start a solver or copy/validate supplied options. Load
LocalSearchSolvers to activate the backend; search updates the telemetry in place.
"""
struct LocalSearchOptimizer <: AbstractOptimizer
    options::Any
    strategy_builder::Any
    telemetry::Dict{Symbol, Any}
end

LocalSearchOptimizer(options) = LocalSearchOptimizer(options, nothing, Dict{Symbol, Any}())
function LocalSearchOptimizer(options, strategy_builder)
    return LocalSearchOptimizer(options, strategy_builder, Dict{Symbol, Any}())
end

@testitem "LocalSearchOptimizer" tags=[:extension, :local_search_solvers] default_imports=false begin
    import CompositionalNetworks: Transformation, Arithmetic, Aggregation, SimpleFilter
    import CompositionalNetworks: LocalSearchOptimizer, explore_learn, Comparison, ICN
    import CompositionalNetworks: generate_configurations, check_weights_validity, hamming,
                                  solutions
    import ConstraintDomains: domain
    import LocalSearchSolvers
    import Test: @test

    test_icn = ICN(;
        parameters = [:dom_size, :numvars, :val],
        layers = [Transformation, Arithmetic, Aggregation, Comparison],
        connection = [1, 2, 3, 4]
    )

    function allunique_val(x; val)
        for i in 1:(length(x) - 1)
            for j in (i + 1):length(x)
                if x[i] == x[j]
                    if x[i] != val
                        return false
                    end
                end
            end
        end
        return true
    end

    function allunique_vals(x; vals)
        for i in 1:(length(x) - 1)
            for j in (i + 1):length(x)
                if x[i] == x[j]
                    if !(x[i] in vals)
                        return false
                    end
                end
            end
        end
        return true
    end

    domains = [domain([1, 2, 3, 4]) for _ in 1:4]
    options = LocalSearchSolvers.Options(
        iteration = (false, 10),
        time_limit = Inf,
        print_level = :silent,
        log_to_file = false,
        use_progress_meter = false
    )
    optimizer = LocalSearchOptimizer(options)
    function reported_validity_is_exact(result, concept; parameters...)
        network, reported = result
        configurations = generate_configurations(concept, domains; parameters...)
        solution_vector = [configuration.x for configuration in solutions(configurations)]
        structural = check_weights_validity(network, network.weights)
        exact = structural && iszero(
            hamming(
            network,
            configurations,
            solution_vector;
            weights_validity = structural,
            network.constants...,
            parameters...
        ),
        )
        return reported == exact
    end

    learned_val = explore_learn(
        domains, allunique_val, optimizer; icn = test_icn, val = 3)
    @test reported_validity_is_exact(learned_val, allunique_val; val = 3)
    @test optimizer.telemetry[:requested_iterations] == 10
    @test optimizer.telemetry[:exact_fixed_work]
    @test !optimizer.telemetry[:time_limit_reached]

    new_test_icn = ICN(;
        parameters = [:dom_size, :numvars, :vals],
        layers = [SimpleFilter, Transformation, Arithmetic, Aggregation, Comparison],
        connection = [1, 2, 3, 4, 5]
    )

    learned_vals = explore_learn(
        domains, allunique_vals, optimizer; icn = new_test_icn, vals = [3, 4])
    @test reported_validity_is_exact(learned_vals, allunique_vals; vals = [3, 4])
end
