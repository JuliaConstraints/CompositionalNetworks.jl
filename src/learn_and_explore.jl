"""
    generate_configurations(concept, domains::Vector{<:DiscreteDomain}; parameters...)

Explore the supplied domains using ConstraintDomains' Boolean concept callback
and return a set of labelled `Solution`/`NonSolution` configurations. Collect each
explored assignment into its own vector. Exploration callback errors propagate;
this helper adds no independent time/sample bound to the domain explorer.
"""
function generate_configurations(
        concept::Function,
        domains::Vector{<:DiscreteDomain};
        parameters...
)::Configurations
    output = explore(domains, concept; parameters...)
    return Set([Solution.(collect.(output[1]))..., NonSolution.(collect.(output[2]))...])
end

"""
    explore_learn(domains, concept, optimizer_config; icn=ICN(...),
        configurations=nothing, metric_function=[hamming, manhattan],
        candidate_observer=nothing, parameters...)

Generate labelled configurations when absent, set the network's `dom_size` and
`numvars` constants from the domains, and call the selected learning backend.
Return the backend's `network => validity` result. Supplied configurations are
used without relabelling; the network/constants and backend telemetry may mutate.
Empty domains fail the maximum-domain calculation. Forward the candidate observer
and concept parameters; no additional backend is selected implicitly.
"""
function explore_learn(
        domains::Vector{<:DiscreteDomain},
        concept::Function,
        optimizer_config::T;
        icn = ICN(; parameters = [:dom_size, :num_variables]),
        configurations = nothing,
        metric_function = [hamming, manhattan],
        candidate_observer = nothing,
        parameters...
) where {T <: AbstractOptimizer}
    #=
    if :vals in icn.parameters && haskey(parameters, :vals)
        vals = parameters[:vals]
        param = Base.structdiff((; parameters...,), NamedTuple{(:vals,)})
        params = [(val=i, param...) for i in vals]

        new_icn = deepcopy(icn)
        delete!(new_icn.parameters.dict, :vals)
        push!(new_icn.parameters, :val)

        p = Pair{<:AbstractICN,Bool}[]
        Threads.@threads for i in 1:length(params)

            if isnothing(configurations)
                concept_new = ((x; parames...) -> concept(x; vals=(f = y -> (z = copy(y); z[i] = parames[:val]; z); f(vals)), param...))
                configurations = generate_configurations(concept_new, domains; params[i]...)
            end

            icn.constants[:dom_size] = maximum(length, domains)
            icn.constants[:numvars] = length(rand(configurations).x)

            deep_icn = deepcopy(new_icn)

            push!(p, optimize!(deep_icn, configurations, metric_function, optimizer_config; icn.constants..., params[i]...))
        end
        return p
    else
    =#
    if isnothing(configurations)
        configurations = generate_configurations(concept, domains; parameters...)
    end

    icn.constants[:dom_size] = maximum(length, domains)
    icn.constants[:numvars] = length(domains)

    return optimize!(
        icn,
        configurations,
        metric_function,
        optimizer_config;
        candidate_observer,
        icn.constants...,
        parameters...
    )
    # end
end
