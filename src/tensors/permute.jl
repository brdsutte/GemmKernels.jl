using CUDA

# 32-bit integer literals in the kernels (1I32 == Int32(1)), so that index arithmetic stays 32-bit
struct Int32Literal end
const I32 = Int32Literal()
Base.:(*)(x::Integer, ::Int32Literal) = Int32(x)

# Permuting dense column-major tensors on the GPU: dst = permutedims(src, perm), as the
# transposition step of ALGO_TGETT (see contraction.jl). CUDA.jl's generic permutedims! reads
# or writes with a stride and runs 3.5-38 times slower than a plain copy of the tensor on the
# TCCG operands (RTX 2080 Ti and RTX 4070, 2 December 2026); these kernels read and write
# contiguously:
# - when the stride-1 mode stays first (perm[1] == 1), a warp copies whole rows of that mode, in
#   both tensors contiguous;
# - otherwise, a thread block transposes a tile of src's stride-1 mode and the mode that becomes
#   dst's stride-1 mode through shared memory, as in a matrix transpose, for one combination
#   of the other modes.
# Modes that stay next to each other, in the same order, are merged first (fewer, longer modes).
#
# A first version computed every block's position with 64-bit divisions in every thread, and
# copied one element per thread in the first case: 2-9 times slower than a copy on the RTX 2080
# Ti, 2-3 times on the RTX 4070 (3 December 2026), where 64-bit division is emulated and slow.
# Now the indices are 32-bit, the other modes' offsets are computed once per block (tiles) or
# per warp and row (rows), and a thread copies 4-16 elements; and the tiles' blocks run in the
# order of memory (see permute_tiled_kernel).

const PERMUTE_ROWS = 8          # warps per block (threads: 32 x PERMUTE_ROWS)
const PERMUTE_ROWS_PER_WARP = 4 # rows a warp copies in the first case
const PERMUTE_SEGMENT = 1024    # elements of a row per block in the first case

# the offsets in src and dst of the element whose indices in the modes other than `skip1` and
# `skip2` are given by `rest` (0-based, counted over those modes in src order, or in the order
# `order` gives: src's modes in the order they are visited)
@inline permute_base(rest::Int32, ext::NTuple{N,Int32}, sstride::NTuple{N,Int32},
                     dstride::NTuple{N,Int32}, skip1, skip2) where N =
    permute_base(rest, ext, sstride, dstride, skip1, skip2, ntuple(identity, Val(N)))
@inline function permute_base(rest::Int32, ext::NTuple{N,Int32}, sstride::NTuple{N,Int32},
                              dstride::NTuple{N,Int32}, skip1, skip2, order::NTuple{N,Int}) where N
    src_off = 0I32
    dst_off = 0I32
    for k in 1:N
        i = @inbounds order[k]
        (i == skip1 || i == skip2) && continue
        e = @inbounds ext[i]
        idx = rest % e
        rest = rest ÷ e
        src_off += idx * @inbounds sstride[i]
        dst_off += idx * @inbounds dstride[i]
    end
    return src_off, dst_off
end

# grid: one block per TILE x TILE tile, numbered with the tile along src's mode 1 fastest, then
# the tile along mode q (dst's mode 1), then the combination of the other modes, in the order
# `order` gives (src's). So the blocks that run at the same time cover one stretch of both
# tensors: numbered the other way round (the other modes fastest), each 32-byte sector of dst
# was written in parts by blocks that ran far apart, and evicted from L2 in between, which
# wrote 4.6 times the tensor to DRAM for TCCG TC28 on an RTX 2080 Ti (3 December 2026).
# Visiting the other modes in dst's order instead made the permutations of TC14, TC20 and TC28
# 1.2-1.8 times slower on both GPUs (3 December), so src's order it is.
function permute_tiled_kernel(dst, src, ext::NTuple{N,Int32}, sstride::NTuple{N,Int32},
                              dstride::NTuple{N,Int32}, q::Int, order::NTuple{N,Int},
                              tiles1::Int32, tilesq::Int32, ::Val{TILE}) where {N, TILE}
    T = eltype(dst)
    # pad the tile's columns by 4 bytes, so that reading a row of it is free of bank conflicts
    tile = CuStaticSharedArray(T, (TILE + max(1, 4 ÷ sizeof(T)), TILE))
    b = blockIdx().x - 1I32
    t1 = (b % tiles1) * Int32(TILE)
    b ÷= tiles1
    tq = (b % tilesq) * Int32(TILE)
    rest = b ÷ tilesq
    src_base, dst_base = permute_base(rest, ext, sstride, dstride, 1, q, order)
    tx = threadIdx().x          # 1:32
    ty = threadIdx().y          # 1:PERMUTE_ROWS
    e1 = @inbounds ext[1]
    eq = @inbounds ext[q]
    sq = @inbounds sstride[q]
    d1 = @inbounds dstride[1]

    # read: consecutive threads along src's stride-1 mode
    for c in 0I32:Int32(TILE ÷ 32 - 1)
        x = c * 32I32 + tx                      # 1:TILE
        i1 = t1 + x
        for k in 0I32:Int32(TILE ÷ PERMUTE_ROWS - 1)
            y = k * Int32(PERMUTE_ROWS) + ty    # 1:TILE
            iq = tq + y
            if i1 <= e1 && iq <= eq
                @inbounds tile[x, y] = src[src_base + i1 + (iq - 1I32) * sq]
            end
        end
    end
    sync_threads()

    # write: consecutive threads along mode q, dst's stride-1 mode
    for c in 0I32:Int32(TILE ÷ 32 - 1)
        y = c * 32I32 + tx
        iq = tq + y
        for k in 0I32:Int32(TILE ÷ PERMUTE_ROWS - 1)
            x = k * Int32(PERMUTE_ROWS) + ty
            i1 = t1 + x
            if i1 <= e1 && iq <= eq
                @inbounds dst[dst_base + iq + (i1 - 1I32) * d1] = tile[x, y]
            end
        end
    end
    return
end

# grid: x groups of PERMUTE_ROWS * PERMUTE_ROWS_PER_WARP rows (combinations of modes 2:N), y
# segments of PERMUTE_SEGMENT elements of mode 1; a warp copies PERMUTE_ROWS_PER_WARP rows
function permute_rows_kernel(dst, src, ext::NTuple{N,Int32}, sstride::NTuple{N,Int32},
                             dstride::NTuple{N,Int32}, rows::Int32) where N
    lane = threadIdx().x        # 1:32
    warp = threadIdx().y - 1I32
    e1 = @inbounds ext[1]
    e2 = @inbounds ext[2]
    d2 = @inbounds dstride[2]
    first_i = (blockIdx().y - 1I32) * Int32(PERMUTE_SEGMENT)
    last_i = min(e1, first_i + Int32(PERMUTE_SEGMENT))
    r = ((blockIdx().x - 1I32) * Int32(PERMUTE_ROWS) + warp) * Int32(PERMUTE_ROWS_PER_WARP)
    r < rows || return
    # rows are consecutive in src (mode 1 first, then modes 2:N in order): row r starts at r * e1
    src_off = r * e1
    _, dst_off = permute_base(r, ext, sstride, dstride, 1, 0)
    i2 = r % e2                 # the row's index in mode 2, to step to the next row
    for _ in 1:PERMUTE_ROWS_PER_WARP
        i = first_i + lane
        while i <= last_i
            @inbounds dst[dst_off + i] = src[src_off + i]
            i += 32I32
        end
        r += 1I32
        r < rows || break
        src_off += e1
        i2 += 1I32
        if i2 < e2
            dst_off += d2
        else
            # a carry into the next modes: recompute
            i2 = 0I32
            _, dst_off = permute_base(r, ext, sstride, dstride, 1, 0)
        end
    end
    return
end

# the permutation with modes merged that stay next to each other, in the same order, in dst:
# the merged extents in src order, and the merged permutation
function merge_permuted_modes(ext::NTuple{N,Int}, perm::NTuple{N,Int}) where N
    groups = Vector{Vector{Int}}()          # runs of consecutive src modes, in dst order
    for p in perm
        if !isempty(groups) && last(groups[end]) + 1 == p
            push!(groups[end], p)
        else
            push!(groups, [p])
        end
    end
    order = sortperm(first.(groups))        # the groups in src order
    mext = [prod(ext[g]; init = 1) for g in groups[order]]
    mperm = invperm(order)                  # dst's merged modes, as positions in src order
    return mext, mperm
end

export permute_tensor!
"""
    permute_tensor!(dst::AbstractArray{T,N}, src::AbstractArray{T,N}, perm)

`dst = permutedims(src, perm)` for dense column-major arrays on the GPU (CuArrays, or contiguous
views and reshapes of them), reading and writing contiguously (see above). `perm` is a
permutation of `1:N`, as for `permutedims`.
"""
function permute_tensor!(dst::AbstractArray{T,N}, src::AbstractArray{T,N}, perm) where {T,N}
    perm = Tuple(Int.(perm))
    length(perm) == N && isperm(perm) || throw(ArgumentError("$perm is not a permutation of 1:$N"))
    size(dst) == ntuple(i -> size(src, perm[i]), N) ||
        throw(DimensionMismatch("dst has size $(size(dst)), not $(ntuple(i -> size(src, perm[i]), N)) = permutedims(src, $perm)"))
    isempty(src) && return dst
    mext, mperm = merge_permuted_modes(size(src), perm)
    M = length(mext)
    # one mode left: the permutation keeps the order, a copy
    M == 1 && return copyto!(dst, src)
    # 32-bit indices (and the grid's y and z dimensions) suffice for the TCCG operands; larger
    # tensors use CUDA.jl's permutedims!
    length(src) < typemax(Int32) || return permutedims!(dst, src, perm)
    sstride = ntuple(i -> prod(mext[1:i-1]; init = 1), M)
    dext = mext[mperm]
    dstride_dst = ntuple(j -> prod(dext[1:j-1]; init = 1), M)
    # dst's stride of every merged mode, in src's order of the modes
    imperm = invperm(mperm)
    dstride = ntuple(i -> dstride_dst[imperm[i]], M)
    ext32 = ntuple(i -> Int32(mext[i]), M)
    sstride32 = ntuple(i -> Int32(sstride[i]), M)
    dstride32 = ntuple(i -> Int32(dstride[i]), M)
    q = mperm[1]
    if q == 1
        rows = prod(mext[2:end]; init = 1)
        per_block = PERMUTE_ROWS * PERMUTE_ROWS_PER_WARP
        segments = cld(mext[1], PERMUTE_SEGMENT)
        segments <= 65535 || return permutedims!(dst, src, perm)
        @cuda threads = (32, PERMUTE_ROWS) blocks = (cld(rows, per_block), segments) permute_rows_kernel(
            dst, src, ext32, sstride32, dstride32, Int32(rows))
    else
        rest = prod(mext[i] for i in 1:M if i != 1 && i != q; init = 1)
        # 64 x 64 tiles, unless 32 x 32 ones waste clearly fewer threads on partial tiles
        # (extents such as 72: 56% of a 32 x 32 tile's threads busy, 32% of a 64 x 64 one's)
        used(t) = mext[1] / (cld(mext[1], t) * t) * mext[q] / (cld(mext[q], t) * t)
        tile = used(64) >= used(32) - 0.05 ? 64 : 32
        tiles1 = cld(mext[1], tile)
        tilesq = cld(mext[q], tile)
        blocks = tiles1 * tilesq * rest
        blocks < typemax(Int32) || return permutedims!(dst, src, perm)
        # the other modes in src's order (see permute_tiled_kernel)
        order = ntuple(identity, M)
        @cuda threads = (32, PERMUTE_ROWS) blocks = blocks permute_tiled_kernel(
            dst, src, ext32, sstride32, dstride32, q, order, Int32(tiles1), Int32(tilesq), Val(tile))
    end
    return dst
end
