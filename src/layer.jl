"""
    AbstractLayer

Base type of ICN operation layers. A concrete layer exposes its name, mutex
selection policy, argument/result type pair, source expressions, and callable
operation catalogue for evaluation and composition.
"""
abstract type AbstractLayer end

# const AbstractLayerInput{T, N} = Union{AbstractVector{T}, NTuple{T, N}} # consider this in the future

"""
    LayerCore(name::Symbol, mutex::Bool, argument_types::Pair, expressions)

Build a layer from Julia function expressions. Parse expressions as
`Expronicon.JLFunction`, annotate untyped positional arguments using the input
type list, add forwarding keyword parameters, and evaluate generated functions
in this package's module. Store source objects and callables in the supplied
catalogue shape. `mutex=true` requires exactly one selected operation in an ICN.
Construction executes trusted Julia definitions; it is not a source sandbox.
"""
struct LayerCore{Q, E, F} <: AbstractLayer
    name::Symbol
    mutex::Bool
    argtype::Q
    fnexprs::E
    fn::F
    function LayerCore(name::Symbol, mutex::Bool, Q::Pair, fnexprs)
        fnexprs = map(x -> JLFunction(x), fnexprs)
        for jlexp in fnexprs
            #=
            if isnothing(jlexp.rettype)
            	jlexp.rettype = Q[2]
            end
            =#
            for (i, arg) in enumerate(jlexp.args)
                if arg isa Symbol
                    jlexp.args[i] = Expr(:(::), arg, Q[1][i])
                end
            end
            if isnothing(jlexp.kwargs)
                jlexp.kwargs = [:(params...)]
            else
                push!(jlexp.kwargs, :(params...))
            end
        end
        functions = map(x -> eval(codegen_ast(x)), fnexprs)
        return new{typeof(Q), typeof(fnexprs), typeof(functions)}(
            name, mutex, Q, fnexprs, functions
        )
    end
end
