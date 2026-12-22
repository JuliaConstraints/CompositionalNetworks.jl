@testset "Numerical loading defers the export-only Julia formatter" begin
    formatter_id=Base.PkgId(Base.UUID("98e50ef6-434e-11e9-1051-2b60c6c9e899"), "JuliaFormatter")
    @test !haskey(Base.loaded_modules, formatter_id)
    source="f(x)=x.+1"
    actual=CompositionalNetworks._format_julia_source(source)
    @test haskey(Base.loaded_modules, formatter_id)
    formatter=Base.loaded_modules[formatter_id]
    style=Base.invokelatest(Base.invokelatest(getglobal, formatter, :SciMLStyle))
    expected=Base.invokelatest(Base.invokelatest(getglobal, formatter, :format_text),
        source, style; pipe_to_function_call = false)
    @test actual==expected
    @test CompositionalNetworks._format_julia_source(source)==actual
    network=ICN(parameters = [:dom_size, :numvars, :val])
    fill!(network.weights.parent, false)
    offset=0
    for (layer, selected) in zip(
        network.layers, ((:count_equal_left,), (:product,), (:count_positive,), (:id,)))
        operations=collect(keys(layer.fn))
        for operation in selected
            network.weights.parent[offset + something(findfirst(==(operation), operations))]=true
        end
        offset+=length(layer.fn)
    end
    @test check_weights_validity(network, network.weights)
    generated=last(compose(network; name = :reference_formula, jlfun = false))
    reference=Base.invokelatest(Base.invokelatest(getglobal, formatter, :format_text),
        replace(string(generated), "reference_formula"=>"lazy_formula"), style; pipe_to_function_call = false)
    @test code(network, :Julia; name = "lazy_formula")==reference
end
