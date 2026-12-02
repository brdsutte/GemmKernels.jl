using CUDA

# Permuting dense column-major tensors on the GPU: dst = permutedims(src, perm), as the
# transposition step of ALGO_TGETT (see contraction.jl). CUDA.jl's generic permutedims! reads
# or writes with a stride and runs 3.5-38 times slower than a plain copy of the tensor on the
# TCCG operands (RTX 2080 Ti and RTX 4070, 2 December 2026); these kernels read and write
# contiguously:
# - when the stride-1 mode stays first (perm[1] == 1), every thread copies one element, and
#   consecutive threads handle consecutive elements of that mode in both tensors;
# - otherwise, a thread block transposes a 32 x 32 tile of src's stride-1 mode and the mode
#   that becomes dst's stride-1 mode through shared memory, as in a matrix transpose, for one
#   combination of the other modes.

const PERMUTE_TILE = 32
const PERMUTE_ROWS = 8          # threads per block: PERMUTE_TILE x PERMUTE_ROWS

# the offsets in src and dst of the element whose indices in the modes other than `skip` are
# given by `rest` (0-based, counted over those modes in src order)
@inline function permute_base(rest, ext::NTuple{N,Int}, sstride::NTuple{N,Int},
                              dstride::NTuple{N,Int}, skip1, skip2) where N
    src_off = 0
    dst_off = 0
    for i in 1:N
        (i == skip1 || i == skip2) && continue
        idx = rest % ext[i]
        rest = rest ÷ ext[i]
        src_off += idx * sstride[i]
        dst_off += idx * dstride[i]
    end
    return src_off, dst_off
end

function permute_tiled_kernel(dst, src, ext::NTuple{N,Int}, sstride::NTuple{N,Int},
                              dstride::NTuple{N,Int}, q::Int, tiles1::Int, tilesq::Int) where N
    T = eltype(dst)
    tile = CuStaticSharedArray(T, (PERMUTE_TILE + 1, PERMUTE_TILE))
    b = blockIdx().x - 1
    t1 = b % tiles1; b ÷= tiles1
    tq = b % tilesq; b ÷= tilesq
    src_base, dst_base = permute_base(b, ext, sstride, dstride, 1, q)
    tx = threadIdx().x
    ty = threadIdx().y

    # read: consecutive threads along src's stride-1 mode
    i1 = t1 * PERMUTE_TILE + tx
    for k in 0:(PERMUTE_TILE ÷ PERMUTE_ROWS - 1)
        iq = tq * PERMUTE_TILE + ty + k * PERMUTE_ROWS
        if i1 <= ext[1] && iq <= ext[q]
            @inbounds tile[tx, ty + k * PERMUTE_ROWS] = src[src_base + (i1 - 1) + (iq - 1) * sstride[q] + 1]
        end
    end
    sync_threads()

    # write: consecutive threads along mode q, dst's stride-1 mode
    iq = tq * PERMUTE_TILE + tx
    for k in 0:(PERMUTE_TILE ÷ PERMUTE_ROWS - 1)
        i1 = t1 * PERMUTE_TILE + ty + k * PERMUTE_ROWS
        if i1 <= ext[1] && iq <= ext[q]
            @inbounds dst[dst_base + (iq - 1) + (i1 - 1) * dstride[1] + 1] = tile[ty + k * PERMUTE_ROWS, tx]
        end
    end
    return
end

function permute_rows_kernel(dst, src, ext::NTuple{N,Int}, sstride::NTuple{N,Int},
                             dstride::NTuple{N,Int}, chunks::Int) where N
    b = blockIdx().x - 1
    chunk = b % chunks; b ÷= chunks
    src_base, dst_base = permute_base(b, ext, sstride, dstride, 1, 0)
    i1 = chunk * blockDim().x + threadIdx().x
    if i1 <= ext[1]
        @inbounds dst[dst_base + i1] = src[src_base + i1]
    end
    return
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
    ext = size(src)
    sstride = ntuple(i -> prod(ext[1:i-1]; init = 1), N)
    dext = size(dst)
    dstride_dst = ntuple(j -> prod(dext[1:j-1]; init = 1), N)
    # dst's stride of every mode, in src's order of the modes
    iperm = invperm(perm)
    dstride = ntuple(i -> dstride_dst[iperm[i]], N)
    q = perm[1]
    rest = prod(ext[i] for i in 1:N if i != 1 && i != q; init = 1)
    if q == 1
        threads = min(256, 32 * cld(ext[1], 32))
        chunks = cld(ext[1], threads)
        @cuda threads = threads blocks = chunks * rest permute_rows_kernel(dst, src, ext, sstride, dstride, chunks)
    else
        tiles1 = cld(ext[1], PERMUTE_TILE)
        tilesq = cld(ext[q], PERMUTE_TILE)
        @cuda threads = (PERMUTE_TILE, PERMUTE_ROWS) blocks = tiles1 * tilesq * rest permute_tiled_kernel(
            dst, src, ext, sstride, dstride, q, tiles1, tilesq)
    end
    return dst
end
