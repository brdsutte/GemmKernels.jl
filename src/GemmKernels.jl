module GemmKernels

using CUDA
using LinearAlgebra

# tensor-core programming (alongside CUDA.WMMA)
include("mma.jl")

# utilities
include("tiling.jl")
include("array.jl")
include("utils.jl")

# framework
include("layout.jl")
include("operator.jl")
include("cta-swizzle.jl")
include("config.jl")
include("epilogue.jl")
include("kernel.jl")
include("transform.jl")

# instantiations
include("matmul.jl")

include("tensors/Tensors.jl")

end
