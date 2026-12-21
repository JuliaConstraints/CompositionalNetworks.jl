module JuMPExactExt

import CompositionalNetworks
import CompositionalNetworks: AbstractICN, Configurations, JuMPExactOptimizer
import CompositionalNetworks: apply!, regularization, solutions, training_metric_error
import CompositionalNetworks: training_metric_valid, weights_bias
import CompositionalNetworks: _exact_training_metric, _tie_break_coefficients
import JuMP

const MOI = JuMP.MOI

"""
    _has_candidate(model) -> Bool

Report whether JuMP has at least one result whose primal status is feasible or
nearly feasible. This permits candidate extraction without asserting optimality.
"""
function _has_candidate(model)
    return JuMP.result_count(model) > 0 && JuMP.primal_status(model) in (
        MOI.FEASIBLE_POINT,
        MOI.NEARLY_FEASIBLE_POINT
    )
end

function _matches_objective_bound(model, scaled_cost)
    bound = try
        JuMP.objective_bound(model)
    catch error
        error isa Union{MOI.UnsupportedAttribute, MOI.GetAttributeNotAllowed} || rethrow()
        return false
    end
    # Every feasible master cost is an integer at this scale.
    return isfinite(bound) && ceil(bound) == scaled_cost
end

"""
    _remaining_seconds(deadline)

Return the nonnegative seconds left until a finite wall-clock deadline, otherwise
`Inf`. A reached deadline returns zero and stops further master solves.
"""
function _remaining_seconds(deadline)
    return isfinite(deadline) ? max(0.0, deadline - time()) : Inf
end

"""
    _record_telemetry!(config, model; candidates_evaluated, master_solves, exact,
        termination_reason, last_status, best_training_error, minimum_training_error_seen, best_objective,
        returned_training_error, structural_valid, lower_bound, elapsed_seconds)

Replace and return the optimizer's telemetry dictionary with backend identity,
solve/candidate counts, termination and budget flags, objective/bound information
and elapsed time. `exact` describes the search proof supplied by the caller;
recording telemetry does not itself establish exactness.
"""
function _record_telemetry!(
        optimizer_config,
        model;
        candidates_evaluated,
        master_solves,
        exact,
        termination_reason,
        last_status,
        best_training_error,
        minimum_training_error_seen,
        returned_training_error,
        structural_valid,
        best_objective,
        lower_bound,
        elapsed_seconds
)
    telemetry = optimizer_config.telemetry
    empty!(telemetry)
    telemetry[:backend] = JuMP.solver_name(model)
    telemetry[:candidates_evaluated] = candidates_evaluated
    telemetry[:master_solves] = master_solves
    telemetry[:exact] = exact
    telemetry[:termination_reason] = termination_reason
    telemetry[:optimizer_termination_status] = Symbol(string(last_status))
    telemetry[:time_limit] = optimizer_config.time_limit
    telemetry[:time_limit_reached] = termination_reason == :time_limit
    telemetry[:max_candidates] = optimizer_config.max_candidates
    telemetry[:enumerate_training_exact] = optimizer_config.enumerate_training_exact
    telemetry[:candidate_limit_reached] = termination_reason == :candidate_limit
    telemetry[:best_training_error] = best_training_error
    telemetry[:minimum_training_error_seen] = minimum_training_error_seen
    telemetry[:training_error_optimality_proven] = termination_reason === :exhausted ||
                                                   iszero(minimum_training_error_seen)
    telemetry[:returned_training_error] = returned_training_error
    telemetry[:returned_training_error_optimality_proven] = structural_valid &&
                                                            telemetry[:training_error_optimality_proven] &&
                                                            returned_training_error ==
                                                            minimum_training_error_seen
    telemetry[:best_objective] = best_objective
    telemetry[:lower_bound] = lower_bound
    telemetry[:elapsed_seconds] = elapsed_seconds
    return telemetry
end

"""
    CompositionalNetworks.optimize!(icn, configurations, metric, config::JuMPExactOptimizer;
        candidate_observer=nothing, parameters...)

Enumerate binary layer selections using a JuMP master with structural constraints
and tie-break objective, evaluating the real training metric outside the solver.
Require at least one training solution and finite, nonnegative candidate metrics.
Exclude tested candidates with no-good cuts;
stop on configured budgets or a proven lower bound/exhaustion. The optional
observer receives copied candidate weights and scores, including invalid candidates.
Apply the best valid candidate and return `icn => training_validity`, replacing
telemetry with the actual proof/budget outcome. Throw if no valid candidate was
obtained. An early budget result is not asserted exact; solver/observer errors
propagate, and the supplied optimizer factory/attributes control backend behavior.
"""
function CompositionalNetworks.optimize!(
        icn::T,
        configurations::Configurations,
        metric_function::Union{Function, Vector{Function}},
        optimizer_config::JuMPExactOptimizer;
        candidate_observer = nothing,
        parameters...
) where {T <: AbstractICN}
    started_at = time()
    deadline = isfinite(optimizer_config.time_limit) ?
               started_at + optimizer_config.time_limit : Inf
    solution_vector = [configuration.x for configuration in solutions(configurations)]
    isempty(solution_vector) && throw(ArgumentError(
        "exact ICN learning requires at least one solution in the training configurations"
    ))

    model = JuMP.Model(optimizer_config.optimizer_factory)
    # A default MIP gap can exceed the separation between consecutive master
    # costs. Keep explicit backend attributes authoritative.
    for attribute in (MOI.RelativeGapTolerance(), MOI.AbsoluteGapTolerance())
        if MOI.supports(JuMP.backend(model), attribute)
            JuMP.set_attribute(model, attribute, 0.0)
        end
    end
    for attribute in optimizer_config.attributes
        JuMP.set_optimizer_attribute(model, first(attribute), last(attribute))
    end
    optimizer_config.silent && JuMP.set_silent(model)

    count = length(icn.weights)
    weights = JuMP.@variable(model, [1:count], Bin)
    offset = 1
    for (index, layer) in enumerate(icn.layers)
        range = offset:(offset + icn.weightlen[index] - 1)
        if layer.mutex
            JuMP.@constraint(model, sum(weights[range])==1)
        else
            JuMP.@constraint(model, sum(weights[range])>=1)
        end
        offset = last(range) + 1
    end

    coefficients = _tie_break_coefficients(icn)
    # Scaling by a common denominator lets the master distinguish costs
    # without rounding the coefficients or any binary objective value.
    scale = mapreduce(denominator, lcm, coefficients)
    integer_coefficients = [numerator(coefficient * scale) for coefficient in coefficients]
    master_costs_exact = sum(integer_coefficients) <= big(2)^53
    master_coefficients = Float64.(master_costs_exact ? integer_coefficients : coefficients)
    JuMP.@objective(model,
        Min,
        sum(master_coefficients[index] * weights[index] for index in eachindex(weights)),)

    working_icn = deepcopy(icn)
    best_weights = nothing
    best_training_error = Inf
    best_raw_training_error = Inf
    minimum_training_error_seen = Inf
    best_objective = Inf
    best_exact_objective = Inf
    scores_exact = true
    candidates_evaluated = 0
    master_solves = 0
    lower_bound = 0.0
    exact = false
    termination_reason = :unknown
    last_status = MOI.OPTIMIZE_NOT_CALLED

    while candidates_evaluated < optimizer_config.max_candidates
        remaining = _remaining_seconds(deadline)
        if iszero(remaining)
            termination_reason = :time_limit
            break
        elseif isfinite(remaining)
            JuMP.set_time_limit_sec(model, remaining)
        end

        JuMP.optimize!(model)
        master_solves += 1
        last_status = JuMP.termination_status(model)

        if last_status == MOI.INFEASIBLE
            exact = scores_exact && !isnothing(best_weights)
            termination_reason = :exhausted
            break
        elseif !_has_candidate(model)
            termination_reason = last_status == MOI.TIME_LIMIT ? :time_limit :
                                 :backend_stopped
            break
        end

        candidate = BitVector(JuMP.value(weight) >= 0.5 for weight in weights)
        candidate_bound = sum(
            coefficients[index] * candidate[index] for index in eachindex(candidate)
        )
        proved_bound = last_status == MOI.OPTIMAL && master_costs_exact &&
                       _matches_objective_bound(model, candidate_bound * scale)
        if proved_bound
            lower_bound = Float64(candidate_bound)
            if !optimizer_config.enumerate_training_exact &&
               scores_exact && best_exact_objective <= candidate_bound
                exact = true
                termination_reason = :lower_bound
                break
            end
        end

        structural_valid = apply!(working_icn, candidate)
        if !structural_valid
            candidates_evaluated += 1
            isnothing(candidate_observer) || candidate_observer((;
                weights = copy(candidate),
                structural_valid = false,
                training_error = Inf,
                objective = Inf
            ))
            JuMP.@constraint(model,
                sum(candidate[index] ? 1 - weights[index] : weights[index]
            for index in eachindex(weights))>=1,)
            continue
        end
        raw_error = training_metric_error(
            working_icn,
            configurations,
            solution_vector,
            metric_function;
            weights_validity = structural_valid,
            parameters...
        )
        training_error = Float64(raw_error)
        isfinite(training_error) || throw(ArgumentError(
            "the ICN training metric must return a finite value for valid weights"
        ))
        raw_error >= 0 || throw(ArgumentError(
            "JuMPExactOptimizer requires a non-negative ICN training metric"
        ))
        if raw_error < minimum_training_error_seen
            minimum_training_error_seen = raw_error
        end
        objective = training_error + weights_bias(candidate) + regularization(working_icn)
        exact_metric = _exact_training_metric(raw_error)
        scores_exact &= exact_metric
        exact_objective = Rational{BigInt}(exact_metric ? raw_error : training_error) +
                          candidate_bound
        candidates_evaluated += 1

        if !isnothing(candidate_observer)
            candidate_observer((;
                weights = copy(candidate),
                structural_valid,
                training_error,
                objective
            ))
        end
        if exact_objective < best_exact_objective
            best_weights = copy(candidate)
            best_training_error = training_error
            best_raw_training_error = raw_error
            best_objective = objective
            best_exact_objective = exact_objective
        end

        if iszero(raw_error) && proved_bound &&
           !optimizer_config.enumerate_training_exact &&
           scores_exact && best_exact_objective <= candidate_bound
            exact = true
            termination_reason = :zero_error
            break
        elseif last_status != MOI.OPTIMAL
            termination_reason = last_status == MOI.TIME_LIMIT ? :time_limit :
                                 :backend_stopped
            break
        end

        JuMP.@constraint(model,
            sum(candidate[index] ? 1 - weights[index] : weights[index]
        for index in eachindex(weights))>=1,)
    end

    if termination_reason == :unknown
        termination_reason = :candidate_limit
    end
    isnothing(best_weights) && error(
        "the exact ICN optimizer did not obtain a structurally valid candidate " *
        "(termination: $(termination_reason), backend: $(last_status))",
    )

    structural_valid = apply!(icn, best_weights)
    validity = training_metric_valid(
        icn,
        configurations,
        solution_vector,
        metric_function;
        weights_validity = structural_valid,
        parameters...
    )
    _record_telemetry!(
        optimizer_config,
        model;
        candidates_evaluated,
        master_solves,
        exact,
        termination_reason,
        last_status,
        best_training_error,
        minimum_training_error_seen,
        returned_training_error = best_raw_training_error,
        structural_valid,
        best_objective,
        lower_bound,
        elapsed_seconds = time() - started_at
    )
    return icn => validity
end

end
