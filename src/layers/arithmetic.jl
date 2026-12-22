"""
    _aligned_vector_difference(vectors)

Subtract exactly two vectors with identical axes, returning a new broadcast result.
Reject a different operand count or mismatched axes with `DimensionMismatch`.
"""
function _aligned_vector_difference(vectors)
    length(vectors) == 2 || throw(DimensionMismatch(
        "an aligned vector difference requires exactly two operands"))
    left, right = vectors
    axes(left) == axes(right) || throw(DimensionMismatch(
        "aligned vector operands must have identical axes"))
    return left .- right
end

# Only dense built-in scalars may use an owned intermediate. Custom arrays,
# arbitrary precision and longer reductions keep Base's original implementation.
const _ArithmeticScalar = Union{Int8, Int16, Int32, Int64, Int128,
    UInt8, UInt16, UInt32, UInt64, UInt128, Float16, Float32, Float64}

"""
    _vector_combine(operator, left, right)

Create the initial arithmetic result using vector addition or elementwise
multiplication. Return fresh storage so later dense reduction never uses an input
as scratch, including repeated/aliased operands.
"""
_vector_combine(::typeof(+), left, right) = left + right
_vector_combine(::typeof(*), left, right) = broadcast(*, left, right)

"""
    _short_dense_arithmetic(operator, vectors[, first_vector])

Try an owned left-fold reduction for a Vector containing 3–15 same-length dense
vectors of one supported built-in numeric scalar type. Allocate the first pair's
result, then update it in place; input arrays remain unchanged even when aliased.
Return `nothing` for unsupported containers/types/shapes so callers retain Base's
reduction behavior. Larger reductions are deliberately left to Base to preserve
its reduction tree. This helper is used only for addition/multiplication.
"""
function _short_dense_arithmetic(op::F, vectors) where {F}
    # Base processes arrays shorter than 16 with the first pair followed by a
    # left fold. Avoid changing its pairwise/SIMD reduction tree for larger ones.
    vectors isa Vector && 3 <= length(vectors) < 16 || return nothing
    return _short_dense_arithmetic(op, vectors, first(vectors))
end

# Specialize once on the first operand, even when the layer's output container
# is Vector{AbstractVector}. Mixed types (including Bool promotions) fall back.
function _short_dense_arithmetic(
        op::F, vectors, first_vector::Vector{T}) where {
        F, T <: _ArithmeticScalar}
    isconcretetype(T) || return nothing
    size = length(first_vector)
    for vector in vectors
        vector isa Vector{T} && length(vector) == size || return nothing
    end
    # The initial pair always creates a fresh result. An input may occur several
    # times in vectors: no input, including an aliased one, may become scratch.
    result = _vector_combine(op, first_vector, vectors[2]::Vector{T})
    for position in 3:length(vectors)
        next = vectors[position]::Vector{T}
        @inbounds for index in eachindex(result, next)
            result[index] = op(result[index], next[index])
        end
    end
    return result
end
_short_dense_arithmetic(op, vectors, first_vector) = nothing

"""
    _arithmetic_sum(vectors)

Sum selected vector outputs with the short dense owned reduction when eligible,
otherwise Base `sum`. Empty/error/type-promotion behavior follows the selected
path; no input vector is used as mutable scratch.
"""
function _arithmetic_sum(vectors)
    result = _short_dense_arithmetic(+, vectors)
    return isnothing(result) ? sum(vectors) : result
end

"""
    _arithmetic_product(vectors)

Multiply selected vectors elementwise using the short dense owned reduction when
eligible, otherwise a broadcast-product reduction. Empty inputs follow ordinary
`reduce` behavior, and inputs are never mutated.
"""
function _arithmetic_product(vectors)
    result = _short_dense_arithmetic(*, vectors)
    return isnothing(result) ? reduce((t...) -> broadcast(*, t...), vectors) : result
end

"""
    Arithmetic

Mutex catalogue combining selected transformation vectors into one vector:
`:sum` adds them, `:product` multiplies elementwise, and `:difference` subtracts
exactly two axis-aligned operands. Access callables through `Arithmetic.fn` and
trusted source expressions through `fnexprs`. Shape/count errors propagate.
"""
const Arithmetic = LayerCore(
    :Arithmetic,
    true,
    (:(AbstractVector{<:AbstractVector}),) => AbstractVector,
    (
        sum = :((x) -> CompositionalNetworks._arithmetic_sum(x)),
        product = :((x) -> CompositionalNetworks._arithmetic_product(x)),
        difference = :((x) -> CompositionalNetworks._aligned_vector_difference(x))
    )
)

@testitem "Aligned arithmetic difference is a binary atomic reducer" begin
    using Test

    @test Arithmetic.fn[:difference]([[3, 1], [1, 4]]) == [2, -3]
    @test_throws DimensionMismatch Arithmetic.fn[:difference]([[1], [2], [3]])
end

## SECTION - Test Items
# @testitem "Arithmetic Layer" tags = [:arithmetic, :layer] begin
#     CN = CompositionalNetworks

#     data = [[1, 5, 2, 4, 3] => 2, [1, 2, 3, 2, 1] => 2]

#     @test CN.ar_sum(map(p -> p.first, data)) == [2, 7, 5, 6, 4]
#     @test CN.ar_prod(map(p -> p.first, data)) == [1, 10, 6, 8, 3]

# end
