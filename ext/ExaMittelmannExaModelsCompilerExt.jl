# Compiling Mittelmann instances into one shared library.
#
# Every instance is a fixed model read from its ExaModelsIO file, so its data is
# compiled into the library with it. The library grows with the instances in it, and
# `problems` picks them; `chunk = (k, N)` compiles the k-th of N parts, which cnlplib's
# library workflow builds in parallel and joins. The device tier does not take buffered
# subexpressions, so with `device` an instance that has them (`WM_CFy`) is left out.
module ExaMittelmannExaModelsCompilerExt

import ExaMittelmann
import ExaModelsCompiler
import ExaModelsIO
using ExaModelsCompiler: compile_library, select

# An instance name is not always a C identifier (`qcqp500-1c`); the prefix is the name in
# lowercase with every other character replaced by `_` (`narx_cfy`, `qcqp500_1c`).
_prefix(name::AbstractString) = Symbol(replace(lowercase(name), r"[^a-z0-9_]" => "_"))

_buffered(name) = get(ExaMittelmann.INSTANCES[name], "buffered", false)

"""
    compile_all(ExaMittelmann; path = "@mittelmann", problems, chunk = nothing,
                only = nothing, exclude = (), kwargs...)

Compile the instances named in `problems` into one shared library, each as a fixed
model under its name in lowercase with non-identifier characters replaced by `_`. The default is
the 47 instances scored in the benchmark table. `chunk = (k, N)` compiles only the k-th
(from 0) of N interleaved parts of the sorted list. With `device`, instances with buffered
subexpressions (`WM_CFy`) are left out, with a warning.
"""
function ExaModelsCompiler.compile_all(
    ::Val{ExaMittelmann};
    path = "@mittelmann",
    problems = ExaMittelmann.mittelmann_instances(; benchmark = true),
    chunk = nothing,
    only = nothing,
    exclude = (),
    kwargs...,
)
    names = sort!(unique(String.(problems)))
    if chunk !== nothing
        k, n = chunk
        0 <= k < n || throw(ArgumentError("chunk = ($k, $n): need 0 <= k < N"))
        names = names[(k + 1):n:end]   # interleaved, so large and small instances spread out
    end
    if get(kwargs, :device, :cpu) !== :cpu
        bad = filter(_buffered, names)
        isempty(bad) || @warn "left out of the device library (buffered subexpressions): $(join(bad, ", "))"
        names = filter(!_buffered, names)
    end
    pairs = [_prefix(n) => n for n in names]
    allunique(first.(pairs)) || throw(ArgumentError("two instances map to one prefix"))
    # Filter before reading: reading the files is the expensive part of assembling here.
    kept = Set(first.(select([p => nothing for p in first.(pairs)]; only, exclude)))
    models = [prefix => ExaModelsIO.read_core(ExaMittelmann.mittelmann_file(name))
              for (prefix, name) in pairs if prefix in kept]
    return compile_library(path, models...; kwargs...)
end

end # module
