using CompositionalNetworks

using Aqua
using ExplicitImports
using JET
using Test
using TestItemRunner

include("lazy_formatter.jl")

@testset "Package tests: CompositionalNetworks" begin
    include("Aqua.jl")
    include("ExplicitImports.jl")
    include("JET.jl")
    include("TestItemRunner.jl")
    include("evaluation_selection.jl")
    include("composition_record.jl")
    include("primitive_record.jl")
    include("prepared_primitive.jl")
    include("arithmetic_owned.jl")
end
