@testset "TestItemRunner" begin
    @run_package_tests filter = item -> !(:local_search_solvers in item.tags)
end
