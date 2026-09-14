mod error;
mod f32_scalar;
mod f32_simd;

pub use error::{KernelError, KernelResult};
pub use f32_scalar::{
    add_f32, matmul_f32, matmul_f32_parallel, matmul_gguf_q4_0_f32, matmul_gguf_q4_0_f32_parallel,
    matmul_gguf_q8_0_f32, matmul_gguf_q8_0_f32_parallel, matmul_q4_f32, matmul_q4_f32_parallel,
    matmul_q6_k_f32, matmul_q6_k_f32_parallel, matmul_q8_f32, matmul_q8_f32_parallel, mul_f32,
    rms_norm_f32, softmax_f32, softmax_rows_f32, unpack_q6_k_value, MatmulGgufF32Dims,
    MatmulQ4F32Dims, MatmulQ6KF32Dims, MatmulQ8F32Dims, ThreadPoolConfig, GGUF_Q4_0_BLOCK_BYTES,
    GGUF_Q4_0_BLOCK_SIZE, GGUF_Q8_0_BLOCK_BYTES, GGUF_Q8_0_BLOCK_SIZE, Q6_K_BLOCK_BYTES,
    Q6_K_BLOCK_SIZE,
};
pub use f32_simd::{matmul_f32_auto, matmul_f32_avx2_available, matmul_f32_avx2_fma, SimdBackend};
