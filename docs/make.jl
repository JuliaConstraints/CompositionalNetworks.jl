using CompositionalNetworks
using Documenter

makedocs(;
    root = @__DIR__,
    sitename = "CompositionalNetworks.jl",
    remotes = nothing,
    format = Documenter.HTML(; prettyurls = false, edit_link = nothing, repolink = nothing),
    pages = [
        "Getting started" => "index.md",
        "Previewing moves" => "moves.md",
        "Memory and performance" => "performance.md",
        "Incremental API" => "reference.md",
    ],
)
