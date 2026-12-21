"""
    Aggregation

Mutex vector-to-scalar catalogue: sum, element/zero/positive/predicate counts,
maximum/minimum, first-or-zero, argmin/argmax and explicit-index access. Empty
maximum and minimum both return `typemax(eltype(x))`; empty first returns scalar
zero and empty argmin/argmax return index 0. `:at` uses ordinary checked indexing.
These actual sentinel policies may differ from Base extrema identities; callers
must compose appropriate comparison/validity semantics. Access operations via `fn`.
"""
const Aggregation = LayerCore(
    :Aggregation,
    true,
    (:(AbstractVector),) => Real,
    (
        sum = :((x) -> sum(x)),
        count_elements = :((x) -> length(x)),
        count_zero = :((x) -> count(iszero, x)),
        count_positive = :((x) -> count(i -> i > 0, x)),
        count_op_val = :((x; val, op) -> count(i -> op(i, val), x)),
        maximum = :((x) -> isempty(x) ? typemax(eltype(x)) : maximum(x)),
        minimum = :((x) -> isempty(x) ? typemax(eltype(x)) : minimum(x)),
        first_or_zero = :((x) -> isempty(x) ? zero(eltype(x)) : first(x)),
        argmin = :((x) -> isempty(x) ? 0 : argmin(x)),
        argmax = :((x) -> isempty(x) ? 0 : argmax(x)),
        at = :((x; id) -> x[id]),
    ),
)

## SECTION - Test Items
# @testitem "Aggregation Layer" tags = [:aggregation, :layer] begin
#     CN = CompositionalNetworks

#     data = [[1, 5, 2, 4, 3] => 2, [1, 2, 3, 2, 1] => 2]

#     @test CN.ag_sum(data[1].first) == 15
#     @test CN.ag_sum(data[2].first) == 9

#     @test CN.ag_count_positive(data[1].first) == 5
#     @test CN.ag_count_positive(data[2].first) == 5
#     @test CN.ag_count_positive([1, 0, 1, 0, 1]) == 3
# end
