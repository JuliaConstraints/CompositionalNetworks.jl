"""
    hamming(x, X)

Return the minimum Hamming distance from `x` to any assignment in `X`, counting
unequal entries rather than their numeric difference. Require a nonempty
collection of compatible assignments; distance/reduction errors propagate.
"""
hamming(x, X) = mapreduce(y -> Distances.hamming(x, y), min, X)

"""
Count concept/penalty mismatches, without imposing a numerical distance target.

Solutions require a finite zero, non-solutions a finite strictly positive penalty.
Structural invalidity is not a candidate penalty function. This metric permits
constructive feasibility learning independently of Hamming or Manhattan accuracy.
"""
function zero_set_loss(
        icn::AbstractICN, configurations::Configurations, solution_vector = nothing;
        weights_validity::Bool = true, parameters...)
    weights_validity || return Inf
    loss = 0
    for config in configurations
        cost = evaluate(icn, config; parameters...)
        correct = isfinite(cost) && (config isa Solution ? iszero(cost) : cost > 0)
        loss += !correct
    end
    return Float64(loss)
end

"""
    hamming(icn, configurations, solution_vector; weights_validity=true, parameters...)

Sum absolute differences between network penalties and each assignment's minimum
Hamming distance to known solutions. Return `Inf` immediately for invalid weights.
The solution vector must be nonempty; evaluate/distance errors propagate.
"""
function hamming(
        icn::AbstractICN,
        configurations::Configurations,
        solution_vector;
        weights_validity::Bool = true,
        parameters...
)
    weights_validity || return Inf
    return sum(
        x -> abs(evaluate(icn, x; parameters...) - hamming(x.x, solution_vector)),
        configurations
    )
end

"""
    minkowski(x, X, p)

Return the minimum Minkowski distance of order `p` from `x` to an assignment in
the nonempty collection `X`. Shape/order validation follows Distances.jl.
"""
minkowski(x, X, p) = mapreduce(y -> Distances.minkowski(x, y, p), min, X)

"""
    manhattan(x, X)

Return the minimum city-block distance from `x` to an assignment in the nonempty
collection `X`. Assignment shape/type errors propagate from Distances.jl.
"""
manhattan(x, X) = mapreduce(y -> Distances.cityblock(x, y), min, X)

"""
    manhattan(icn, configurations, solution_vector; weights_validity=true, parameters...)

Sum absolute differences between network penalties and minimum Manhattan
distances, then divide by `get(icn.constants, :dom_size, 2)-1`. Return `Inf` for
invalid weights. A domain size of one leaves a zero denominator; this metric
does not special-case it. Known solutions must be nonempty.
"""
function manhattan(
        icn::AbstractICN,
        configurations::Configurations,
        solution_vector;
        weights_validity::Bool = true,
        parameters...
)
    weights_validity || return Inf
    return sum(
        x -> abs(evaluate(icn, x; parameters...) - manhattan(x.x, solution_vector)),
        configurations
    ) / (get(icn.constants, :dom_size, 2) - 1)
end

"""
    weights_bias(x)

Return the positional selection bias
`sum(i*log2(1+x[i]))/length(x)^4`. For Boolean weights, lower catalogue positions
have smaller positive contributions. Optimizers add this tie-breaking term to
their training score; empty input is not specially handled.
"""
weights_bias(x) = sum(p -> p[1] * log2(1.0 + p[2]), enumerate(x)) / length(x)^4

@testitem "Learning metrics reject structurally invalid candidates before evaluation" begin
    using Test

    configurations = Set{Configuration}([
        Solution([1, 2]),
        NonSolution([1, 1])
    ])
    network = ICN()
    solution_vector = [[1, 2]]
    @test isinf(hamming(
        network, configurations, solution_vector; weights_validity = false
    ))
    @test isinf(manhattan(
        network, configurations, solution_vector; weights_validity = false
    ))
end
