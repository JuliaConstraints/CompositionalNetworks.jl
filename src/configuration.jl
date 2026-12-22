"""
    AbstractSolution

Base type for labelled training configurations whose `x` field contains an
assignment. `Solution` labels satisfying assignments and `NonSolution` labels
violations; the carrier does not evaluate a concept itself.
"""
abstract type AbstractSolution end

"""
    Solution(x)

Label an assignment as satisfying. Retain `x` by reference without validating it
against any concept; mutation of `x` remains visible through the configuration.
"""
struct Solution <: AbstractSolution
    x::Any
end

"""
    NonSolution(x)

Label an assignment as nonsatisfying. Retain `x` by reference; this constructor
neither computes a violation score nor checks the label against a concept.
"""
struct NonSolution <: AbstractSolution
    x::Any
end

"""
    Configuration

Alias for any labelled `AbstractSolution` subtype used by evaluation and learning.
It does not allocate an assignment or attach a label by itself.
"""
const Configuration{T} = T where {T <: AbstractSolution} # alias

"""
    Configurations

Set type alias for labelled training configurations. The historical type
parameter does not encode the number of assignments; set ordering is unspecified.
"""
const Configurations{N} = Set{<:Configuration}

"""
    solutions(configurations; non_solutions=false)

Return a lazy filter selecting `Solution` entries, or `NonSolution` entries when
requested. The iterator shares the original set/configurations; ordering follows
the set's iteration order rather than a deterministic assignment order.
"""
function solutions(x::Configurations; non_solutions = false)
    return Iterators.filter(r -> isa(r, ifelse(non_solutions, NonSolution, Solution)), x)
end
