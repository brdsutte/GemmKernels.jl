# Compiles (without running anything) pipelined configurations with many accumulators per
# thread from a sweep, both ones that were more than 500x slower than the best configuration
# of their TC and ones that were not, and dumps their SASS and cubin, to find out from the
# machine code why some are thousands of times slower (register spills to local memory?).
#
# Like the tuner's compile workers, it only creates a CUDA context for a moment to wrap fake
# (NULL) tensors, and resets it right away: it allocates no GPU memory and launches nothing.
#
# usage (from the repository root, e.g. on rapper.elis.ugent.be while a sweep runs):
#   nice -n 19 julia +1.11 --project=tuning tuning/inspect-slow.jl tuning/verify/configs.arrow [out dir]
#
# GK_INSPECT_PER_GROUP: configurations per group and kind (slow / fast), default 6.

using CUDA, GemmKernels, DataFrames, Random, Printf
import Arrow

const CONFIGS = ARGS[1]
const OUT = get(ARGS, 2, "slow-sass")
const PER_GROUP = parse(Int, get(ENV, "GK_INSPECT_PER_GROUP", "6"))
include(joinpath(@__DIR__, "wmma-contraction.jl"))

# the RTX 6000 Ada, without asking the device
GemmKernels.OVERRIDE_cap[] = v"8.9"
GemmKernels.OVERRIDE_max_shmem[] = 101376

tool(name) = something(Sys.which(name), let p = "/usr/local/cuda/bin/$name"; isfile(p) ? p : nothing end, Some(nothing))
const CUOBJDUMP = tool("cuobjdump")
const NVDISASM = tool("nvdisasm")

acc(r) = (r.BLOCK_M ÷ r.WARPS_M) * (r.BLOCK_N ÷ r.WARPS_N) ÷ 32
warps(r) = r.WARPS_M * r.WARPS_N

df = DataFrame(Arrow.Table(CONFIGS))
best = combine(groupby(filter(r -> r.status == "success" && r.time > 0, df), :name), :time => minimum => :best)
df = innerjoin(df, best; on = :name)
df.ratio = df.time ./ df.best
pip = filter(r -> r.kernel_str == "pipelined" && acc(r) >= 128, df)

selected = []
Random.seed!(1)
for (a, w) in [(128, 1), (128, 2), (128, 4), (256, 1), (256, 2)]
    group = filter(r -> acc(r) == a && warps(r) == w && isfinite(r.time) && r.time > 0, pip)
    for (kind, cond) in (("slow", r -> r.ratio > 500), ("fast", r -> r.ratio < 30))
        rows = filter(cond, group)
        for r in first(shuffle(collect(eachrow(rows))), PER_GROUP)
            push!(selected, (kind, r))
        end
    end
end
for r in eachrow(filter(r -> r.status == "crashed_during_measure", pip))
    push!(selected, ("crashed", r))
end
println("$(length(selected)) configurations")

delete!(ENV, "GK_PROBLEMS")
problems = Dict(p.name => p for p in generate_problems())
fake_data = Dict()
function data_for(problem)
    get!(fake_data, problem.name) do
        data = allocate_data(problem; fake = true)
        CUDA.device_reset!()
        data
    end
end

mkpath(OUT)
csv = open(joinpath(OUT, "inspect-slow.csv"), "w")
println(csv, "file,kind,name,ratio,acc,warps,compile_s,sass_instructions,max_register,ldl,stl,resources,config")
for (i, (kind, r)) in enumerate(selected)
    problem = problems[r.name]
    row = NamedTuple(r)
    file = @sprintf("%02d-%s", i, kind)
    desc = repr_row(row)
    print("[$i/$(length(selected))] $kind x$(round(r.ratio; digits = 1)): $desc ... "); flush(stdout)
    local args
    t = @elapsed try
        args = prepare(problem, data_for(problem)...; create_params(row)...)
    catch err
        println("failed: ", first(sprint(showerror, err), 200)); flush(stdout)
        continue
    finally
        GemmKernels.Tensors.OVERRIDE_do_override = false
    end
    plan = args.plan.matmulPlan
    image = plan.compiled.image
    cubin = joinpath(OUT, "$file.cubin")
    image isa Vector{UInt8} && write(cubin, image)
    sass = try
        sprint(io -> CUDA.code_sass(io, plan.job))
    catch
        NVDISASM === nothing || !isfile(cubin) ? "" : read(`$NVDISASM -c -g $cubin`, String)
    end
    write(joinpath(OUT, "$file.sass"), sass)
    lines = filter(l -> occursin(r"^\s+(/\*[0-9a-f]+\*/\s+)?@?!?[A-Z]", l), split(sass, '\n'))
    regs = [parse(Int, m.captures[1]) for m in eachmatch(r"\bR(\d+)\b", sass)]
    ldl = count(l -> occursin(r"\bLDL\b", l), lines)
    stl = count(l -> occursin(r"\bSTL\b", l), lines)
    res = ""
    if CUOBJDUMP !== nothing && isfile(cubin)
        out = read(ignorestatus(`$CUOBJDUMP --dump-resource-usage $cubin`), String)
        m = match(r"Resource usage:([^\n]*)", out)
        m === nothing || (res = strip(m.captures[1]))
    end
    maxreg = isempty(regs) ? -1 : maximum(regs)
    println("$(round(t; digits = 1)) s, $(length(lines)) instructions, R$maxreg, LDL $ldl, STL $stl, $res"); flush(stdout)
    println(csv, join([file, kind, r.name, r.ratio, acc(r), warps(r), round(t; digits = 2), length(lines),
                       maxreg, ldl, stl, "\"$res\"", "\"$desc\""], ','))
    flush(csv)
end
close(csv)
println("written to $OUT/")
