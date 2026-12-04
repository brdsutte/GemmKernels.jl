export MMA
"""
    MMA

Warp-level matrix multiply-accumulate with PTX's `mma.sync`, its fragments loaded from shared
memory with `ldmatrix`: the same kind of abstraction for programming the tensor cores as CUDA.jl's
`WMMA` module, at the same level (it knows nothing of GemmKernels' tiles, layouts or operators;
`Operator.MMAOp` builds on it as `Operator.WMMAOp` builds on `WMMA`).

`mma.sync` is what cuBLAS's kernels use: for TCCG TC9, cuTENSOR runs cuBLAS's
`turing_fp16_s1688gemm_fp16_128x128` kernel on an RTX 2080 Ti (mma.sync m16n8k8, 4 warps, 234
registers per thread), 221 μs against GemmKernels' best WMMA kernel's 328 μs (December 2026).
Unlike WMMA, its fragments' thread mapping is documented, so the loads and stores can be chosen:
`ldmatrix` loads a warp's A or B fragment from shared memory in one instruction.

Supported: `Config{16, 8, 16, Float32}` with Float16 A and B: D (16 × 8) = A (16 × 16) ⋅ B (16 × 8)
+ C, as one `mma.sync.aligned.m16n8k16` on devices of compute capability 8.0 and higher, and as two
`mma.sync.aligned.m16n8k8` on 7.5 (chosen when the kernel is compiled, `compute_capability()`).

As with `WMMA`, all functions take the address of the fragment's first element, the leading
dimension (`stride`, in elements) and the memory layout (`ColMajor`, `RowMajor`), and a warp
calls them together (in a one-dimensional thread block). A and B must be in shared memory, with
each run of 8 contiguous elements 16-byte aligned (`ldmatrix`); C and D can be anywhere.
"""
module MMA

using CUDA
using CUDA: compute_capability, @sv_str
using Core: LLVMPtr

# --------------------------
# Configuration and layouts
# --------------------------

"""
    MMA.Config{M, N, K, d_type}

The shape of the operation (`M × K` A, `K × N` B, `M × N` C and D) and the type of D's elements,
as for `WMMA.Config`.
"""
struct Config{M, N, K, d_type} end

abstract type FragmentLayout end
struct ColMajor <: FragmentLayout end
struct RowMajor <: FragmentLayout end

abstract type FragmentUse end
struct MatrixA <: FragmentUse end
struct MatrixB <: FragmentUse end
struct Accumulator <: FragmentUse end

# ---------
# Fragments
# ---------

"""
    MMA.Fragment{U, T, N}

A thread's part of a warp's A (`U = MatrixA`), B (`MatrixB`) or C/D (`Accumulator`): `N`
elements of type `T`, for `Config{16, 8, 16}`:
- A: 4 pairs of Float16 (`T = Half2`), one per 8 × 8 matrix (rows 0-7/8-15 × columns 0-7/8-15):
  row lane ÷ 4, columns 2 (lane % 4) and the next;
- B: 2 pairs (`Half2`), the 8 × 8 matrices k 0-7 and 8-15: k = 2 (lane % 4) and the next,
  n = lane ÷ 4;
- C/D: 4 elements, (g, 2t), (g, 2t + 1), (g + 8, 2t), (g + 8, 2t + 1) with g = lane ÷ 4,
  t = lane % 4.
A and B keep each pair in one 32-bit register, as `ldmatrix` loads it and `mma` takes it: held
as separate Float16 values, LLVM repacked them with shifts and byte permutes before every `mma`
(about 1.9 times the integer instructions in TCCG TC12's main loop, p18). Broadcasting a function
over a fragment applies it to every element, the halves of a pair included, as for
`WMMA.Fragment`.
"""
struct Fragment{U <: FragmentUse, T, N}
    x::NTuple{N, T}
end

for f in (:getindex, :firstindex, :lastindex, :length)
    @eval Base.$f(frag::Fragment, args...) = $f(frag.x, args...)
end

# broadcasting over fragments, as CUDA.WMMA does it
struct FragmentBroadcastStyle <: Broadcast.BroadcastStyle end
Base.BroadcastStyle(::Type{<:Fragment}) = FragmentBroadcastStyle()
Base.BroadcastStyle(s::FragmentBroadcastStyle, ::Broadcast.DefaultArrayStyle{0}) = s
Base.broadcastable(frag::Fragment) = frag
Base.axes(frag::Fragment) = axes(frag.x)
@inline get_index(x, i) = x
@inline get_index(frag::Fragment, i) = frag.x[i]
@inline find_first_fragment(args::Tuple) = find_first_fragment(args[1], Base.tail(args))
@inline find_first_fragment(a::Fragment, tail) = a
@inline find_first_fragment(::Any, tail) = find_first_fragment(tail)
const Half2 = NTuple{2, VecElement{Float16}}
# f on one element; on a pair of halves (A and B), on each half
@inline half(x::NTuple{2, VecElement}, j) = x[j].value
@inline half(x, j) = x
@inline elementwise(f, args...) = any(a -> a isa NTuple{2, VecElement}, args) ?
    (VecElement(f(map(a -> half(a, 1), args)...)), VecElement(f(map(a -> half(a, 2), args)...))) :
    f(args...)
@inline function Base.copy(bc::Broadcast.Broadcasted{FragmentBroadcastStyle})
    frag = find_first_fragment(bc.args)
    N = length(frag.x)
    x = ntuple(i -> elementwise(bc.f, map(arg -> get_index(arg, i), bc.args)...), Val(N))
    return Fragment{fragment_use(frag), eltype(x), N}(x)
end
fragment_use(::Fragment{U}) where {U} = U

# ----------
# Intrinsics
# ----------

# the LLVM types the intrinsics return: {i32, i32, ...} and {float, ...} (an NTuple would be an
# array, see CUDA.WMMA)
struct LLVMStruct2{T}
    x1::T
    x2::T
end
struct LLVMStruct4{T}
    x1::T
    x2::T
    x3::T
    x4::T
end

const SharedPtr{T} = LLVMPtr{T, CUDA.AS.Shared}
for (name, n) in (("x4", 4), ("x2", 2)), trans in ("", ".trans")
    f = Symbol("ldmatrix_", name, trans == "" ? "" : "_trans")
    intr = "llvm.nvvm.ldmatrix.sync.aligned.m8n8.$name$trans.b16"
    ret = n == 4 ? :(LLVMStruct4{UInt32}) : :(LLVMStruct2{UInt32})
    @eval @inline $f(p::SharedPtr{T}) where {T} = ccall($intr, llvmcall, $ret, (SharedPtr{T},), p)
end

@inline half2(x::UInt32) = Base.llvmcall("%r = bitcast i32 %0 to <2 x half>\nret <2 x half> %r", Half2, Tuple{UInt32}, x)
@inline unpack(r::LLVMStruct4{UInt32}) = (half2(r.x1), half2(r.x2), half2(r.x3), half2(r.x4))
@inline unpack(r::LLVMStruct2{UInt32}) = (half2(r.x1), half2(r.x2))

# --------------------
# Loads, stores, MMAs
# --------------------

@inline lane() = Int((threadIdx().x - 1) % 32)
# the address of element (row, col) (0-based) of a matrix at `addr` with leading dimension `stride`
@inline element(addr::LLVMPtr{T}, stride, row, col, ::Type{ColMajor}) where {T} = addr + (row + col * stride) * sizeof(T)
@inline element(addr::LLVMPtr{T}, stride, row, col, ::Type{RowMajor}) where {T} = addr + (row * stride + col) * sizeof(T)

"""
    MMA.load_a(addr, stride, layout, config)

Load the warp's 16 × 16 A fragment at shared-memory address `addr` (`ldmatrix .x4`; `.trans` for
a column-major A, whose rows of 8 elements run along M).
"""
@inline function load_a(addr::SharedPtr{Float16}, stride, ::Type{L}, ::Type{Config{16, 8, 16, DT}}) where {L, DT}
    q, r = lane() ÷ 8, lane() % 8      # the 8 x 8 matrix whose row (8 contiguous elements) this lane addresses
    x = if L === ColMajor
        ldmatrix_x4_trans(element(addr, stride, 8 * (q % 2), 8 * (q ÷ 2) + r, L))
    else
        ldmatrix_x4(element(addr, stride, 8 * (q % 2) + r, 8 * (q ÷ 2), L))
    end
    return Fragment{MatrixA, Half2, 4}(unpack(x))
end

"""
    MMA.load_b(addr, stride, layout, config)

Load the warp's 16 × 8 B fragment at shared-memory address `addr` (`ldmatrix .x2`; `.trans` for
a row-major B, whose rows of 8 elements run along N).
"""
@inline function load_b(addr::SharedPtr{Float16}, stride, ::Type{L}, ::Type{Config{16, 8, 16, DT}}) where {L, DT}
    q, r = (lane() % 16) ÷ 8, lane() % 8   # .x2: lanes 0-15 give the addresses
    x = if L === ColMajor
        ldmatrix_x2(element(addr, stride, 8 * q, r, L))
    else
        ldmatrix_x2_trans(element(addr, stride, 8 * q + r, 0, L))
    end
    return Fragment{MatrixB, Half2, 2}(unpack(x))
end

# the (row, col) of a thread's accumulator elements
@inline function accumulator_element(v)
    g, t = lane() ÷ 4, lane() % 4
    return (g + 8 * ((v - 1) ÷ 2), 2t + (v - 1) % 2)
end

"""
    MMA.load_c(addr, stride, layout, config)

Load the warp's 16 × 8 C fragment at `addr`.
"""
@inline function load_c(addr::LLVMPtr{T}, stride, ::Type{L}, ::Type{Config{16, 8, 16, T}}) where {T, L}
    x = ntuple(Val(4)) do v
        row, col = accumulator_element(v)
        unsafe_load(element(addr, stride, row, col, L), 1, Val(sizeof(T)))
    end
    return Fragment{Accumulator, T, 4}(x)
end

"""
    MMA.fill_c(value, config)

A C fragment with every element `value`.
"""
@inline fill_c(value, ::Type{Config{16, 8, 16, T}}) where {T} =
    Fragment{Accumulator, T, 4}(ntuple(_ -> convert(T, value), Val(4)))

"""
    MMA.store_d(addr, frag, stride, layout, config)

Store the warp's 16 × 8 D fragment `frag` at `addr`.
"""
@inline function store_d(addr::LLVMPtr{T}, frag::Fragment{Accumulator, T, 4}, stride, ::Type{L},
                         ::Type{Config{16, 8, 16, T}}) where {T, L}
    for v in 1:4
        row, col = accumulator_element(v)
        unsafe_store!(element(addr, stride, row, col, L), frag.x[v], 1, Val(sizeof(T)))
    end
    return
end

"""
    MMA.mma(a, b, c, config)

D = A ⋅ B + C for the warp's fragments.
"""
@inline function mma(a::Fragment{MatrixA, Half2, 4}, b::Fragment{MatrixB, Half2, 2},
                     c::Fragment{Accumulator, Float32, 4}, ::Type{Config{16, 8, 16, Float32}})
    if compute_capability() >= sv"8.0"
        d = ccall("llvm.nvvm.mma.m16n8k16.row.col.f32.f32", llvmcall, LLVMStruct4{Float32},
                  (Half2, Half2, Half2, Half2, Half2, Half2, Float32, Float32, Float32, Float32),
                  a.x[1], a.x[2], a.x[3], a.x[4], b.x[1], b.x[2],
                  c.x[1], c.x[2], c.x[3], c.x[4])
    else
        # K 0-7 (A's matrices 1 and 2, B's 1), then K 8-15 (A's 3 and 4, B's 2)
        d = ccall("llvm.nvvm.mma.m16n8k8.row.col.f32.f32", llvmcall, LLVMStruct4{Float32},
                  (Half2, Half2, Half2, Float32, Float32, Float32, Float32),
                  a.x[1], a.x[2], b.x[1], c.x[1], c.x[2], c.x[3], c.x[4])
        d = ccall("llvm.nvvm.mma.m16n8k8.row.col.f32.f32", llvmcall, LLVMStruct4{Float32},
                  (Half2, Half2, Half2, Float32, Float32, Float32, Float32),
                  a.x[3], a.x[4], b.x[2], d.x1, d.x2, d.x3, d.x4)
    end
    return Fragment{Accumulator, Float32, 4}((d.x1, d.x2, d.x3, d.x4))
end

end
