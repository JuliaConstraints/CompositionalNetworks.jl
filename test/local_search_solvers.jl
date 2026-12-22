using Test
using TestItemRunner
import CompositionalNetworks
import LocalSearchSolvers

@testset "LocalSearchSolvers integration" begin
    @test Base.get_extension(CompositionalNetworks, :LocalSearchSolversExt) !== nothing
    results = TestItemRunner.run_tests(dirname(@__DIR__);
        filter = item -> :local_search_solvers in item.tags, verbose = true)
    # Count executed assertions from the selected items only. An empty selection
    # or a suite containing nothing but skipped tests must fail this target.
    counts = Test.get_test_counts(results)
    @test counts.passes + counts.cumulative_passes > 0
    @test counts.broken + counts.cumulative_broken == 0
end
