use crate::{KernelError, KernelResult};
use std::thread;

pub fn add_f32(lhs: &[f32], rhs: &[f32], out: &mut [f32]) -> KernelResult<()> {
    ensure_same_len("rhs", lhs.len(), rhs.len())?;
    ensure_same_len("out", lhs.len(), out.len())?;

    for ((dst, left), right) in out.iter_mut().zip(lhs.iter()).zip(rhs.iter()) {
        *dst = *left + *right;
    }

    Ok(())
}

pub fn mul_f32(lhs: &[f32], rhs: &[f32], out: &mut [f32]) -> KernelResult<()> {
    ensure_same_len("rhs", lhs.len(), rhs.len())?;
    ensure_same_len("out", lhs.len(), out.len())?;

    for ((dst, left), right) in out.iter_mut().zip(lhs.iter()).zip(rhs.iter()) {
        *dst = *left * *right;
    }

    Ok(())
}

pub fn matmul_f32(
    lhs: &[f32],
    rhs: &[f32],
    out: &mut [f32],
    rows: usize,
    inner: usize,
    cols: usize,
) -> KernelResult<()> {
    if rows == 0 || inner == 0 || cols == 0 {
        return Err(KernelError::InvalidDimensions(
            "matmul dimensions must be greater than zero",
        ));
    }

    let lhs_len = checked_matrix_len(rows, inner)?;
    let rhs_len = checked_matrix_len(inner, cols)?;
    let out_len = checked_matrix_len(rows, cols)?;

    ensure_same_len("lhs", lhs_len, lhs.len())?;
    ensure_same_len("rhs", rhs_len, rhs.len())?;
    ensure_same_len("out", out_len, out.len())?;

    for row in 0..rows {
        for col in 0..cols {
            let mut acc = 0.0;
            for depth in 0..inner {
                acc += lhs[row * inner + depth] * rhs[depth * cols + col];
            }
            out[row * cols + col] = acc;
        }
    }

    Ok(())
}

pub fn matmul_f32_parallel(
    lhs: &[f32],
    rhs: &[f32],
    out: &mut [f32],
    rows: usize,
    inner: usize,
    cols: usize,
    config: ThreadPoolConfig,
) -> KernelResult<()> {
    validate_matmul_f32(lhs, rhs, out, rows, inner, cols)?;
    let plan = ParallelPlan::new(rows, config)?;

    if plan.worker_count == 1 {
        return matmul_f32(lhs, rhs, out, rows, inner, cols);
    }

    thread::scope(|scope| {
        for (chunk_index, out_chunk) in out.chunks_mut(plan.rows_per_worker * cols).enumerate() {
            let row_start = chunk_index * plan.rows_per_worker;
            let chunk_rows = out_chunk.len() / cols;
            scope.spawn(move || {
                for local_row in 0..chunk_rows {
                    let row = row_start + local_row;
                    for col in 0..cols {
                        let mut acc = 0.0;
                        for depth in 0..inner {
                            acc += lhs[row * inner + depth] * rhs[depth * cols + col];
                        }
                        out_chunk[local_row * cols + col] = acc;
                    }
                }
            });
        }
    });

    Ok(())
}

pub fn matmul_q8_f32(
    lhs_values: &[i8],
    lhs_scales: &[f32],
    rhs: &[f32],
    out: &mut [f32],
    dims: MatmulQ8F32Dims,
) -> KernelResult<()> {
    if dims.rows == 0 || dims.inner == 0 || dims.cols == 0 || dims.block_size == 0 {
        return Err(KernelError::InvalidDimensions(
            "matmul_q8_f32 dimensions and block_size must be greater than zero",
        ));
    }

    let lhs_len = checked_matrix_len(dims.rows, dims.inner)?;
    let rhs_len = checked_matrix_len(dims.inner, dims.cols)?;
    let out_len = checked_matrix_len(dims.rows, dims.cols)?;
    let expected_scale_len = lhs_len.div_ceil(dims.block_size);

    ensure_same_len("lhs_values", lhs_len, lhs_values.len())?;
    ensure_same_len("lhs_scales", expected_scale_len, lhs_scales.len())?;
    ensure_same_len("rhs", rhs_len, rhs.len())?;
    ensure_same_len("out", out_len, out.len())?;

    for scale in lhs_scales {
        if !scale.is_finite() {
            return Err(KernelError::InvalidInput(
                "matmul_q8_f32 scales must be finite",
            ));
        }
    }

    for row in 0..dims.rows {
        for col in 0..dims.cols {
            let mut acc = 0.0;
            for depth in 0..dims.inner {
                let lhs_index = row * dims.inner + depth;
                let block = lhs_index / dims.block_size;
                let lhs = lhs_values[lhs_index] as f32 * lhs_scales[block];
                acc += lhs * rhs[depth * dims.cols + col];
            }
            out[row * dims.cols + col] = acc;
        }
    }

    Ok(())
}

pub fn matmul_q8_f32_parallel(
    lhs_values: &[i8],
    lhs_scales: &[f32],
    rhs: &[f32],
    out: &mut [f32],
    dims: MatmulQ8F32Dims,
    config: ThreadPoolConfig,
) -> KernelResult<()> {
    validate_matmul_q8_f32(lhs_values, lhs_scales, rhs, out, dims)?;
    let plan = ParallelPlan::new(dims.rows, config)?;

    if plan.worker_count == 1 {
        return matmul_q8_f32(lhs_values, lhs_scales, rhs, out, dims);
    }

    thread::scope(|scope| {
        for (chunk_index, out_chunk) in out.chunks_mut(plan.rows_per_worker * dims.cols).enumerate()
        {
            let row_start = chunk_index * plan.rows_per_worker;
            let chunk_rows = out_chunk.len() / dims.cols;
            scope.spawn(move || {
                for local_row in 0..chunk_rows {
                    let row = row_start + local_row;
                    for col in 0..dims.cols {
                        let mut acc = 0.0;
                        for depth in 0..dims.inner {
                            let lhs_index = row * dims.inner + depth;
                            let block = lhs_index / dims.block_size;
                            let lhs = lhs_values[lhs_index] as f32 * lhs_scales[block];
                            acc += lhs * rhs[depth * dims.cols + col];
                        }
                        out_chunk[local_row * dims.cols + col] = acc;
                    }
                }
            });
        }
    });

    Ok(())
}

pub fn matmul_q4_f32(
    lhs_packed_values: &[u8],
    lhs_scales: &[f32],
    rhs: &[f32],
    out: &mut [f32],
    dims: MatmulQ4F32Dims,
) -> KernelResult<()> {
    if dims.rows == 0 || dims.inner == 0 || dims.cols == 0 || dims.block_size == 0 {
        return Err(KernelError::InvalidDimensions(
            "matmul_q4_f32 dimensions and block_size must be greater than zero",
        ));
    }

    let lhs_len = checked_matrix_len(dims.rows, dims.inner)?;
    let rhs_len = checked_matrix_len(dims.inner, dims.cols)?;
    let out_len = checked_matrix_len(dims.rows, dims.cols)?;
    let expected_packed_len = lhs_len.div_ceil(2);
    let expected_scale_len = lhs_len.div_ceil(dims.block_size);

    ensure_same_len(
        "lhs_packed_values",
        expected_packed_len,
        lhs_packed_values.len(),
    )?;
    ensure_same_len("lhs_scales", expected_scale_len, lhs_scales.len())?;
    ensure_same_len("rhs", rhs_len, rhs.len())?;
    ensure_same_len("out", out_len, out.len())?;

    for scale in lhs_scales {
        if !scale.is_finite() {
            return Err(KernelError::InvalidInput(
                "matmul_q4_f32 scales must be finite",
            ));
        }
    }

    for row in 0..dims.rows {
        for col in 0..dims.cols {
            let mut acc = 0.0;
            for depth in 0..dims.inner {
                let lhs_index = row * dims.inner + depth;
                let block = lhs_index / dims.block_size;
                let lhs = unpack_q4_value(lhs_packed_values, lhs_index) as f32 * lhs_scales[block];
                acc += lhs * rhs[depth * dims.cols + col];
            }
            out[row * dims.cols + col] = acc;
        }
    }

    Ok(())
}

pub fn matmul_q4_f32_parallel(
    lhs_packed_values: &[u8],
    lhs_scales: &[f32],
    rhs: &[f32],
    out: &mut [f32],
    dims: MatmulQ4F32Dims,
    config: ThreadPoolConfig,
) -> KernelResult<()> {
    validate_matmul_q4_f32(lhs_packed_values, lhs_scales, rhs, out, dims)?;
    let plan = ParallelPlan::new(dims.rows, config)?;

    if plan.worker_count == 1 {
        return matmul_q4_f32(lhs_packed_values, lhs_scales, rhs, out, dims);
    }

    thread::scope(|scope| {
        for (chunk_index, out_chunk) in out.chunks_mut(plan.rows_per_worker * dims.cols).enumerate()
        {
            let row_start = chunk_index * plan.rows_per_worker;
            let chunk_rows = out_chunk.len() / dims.cols;
            scope.spawn(move || {
                for local_row in 0..chunk_rows {
                    let row = row_start + local_row;
                    for col in 0..dims.cols {
                        let mut acc = 0.0;
                        for depth in 0..dims.inner {
                            let lhs_index = row * dims.inner + depth;
                            let block = lhs_index / dims.block_size;
                            let lhs = unpack_q4_value(lhs_packed_values, lhs_index) as f32
                                * lhs_scales[block];
                            acc += lhs * rhs[depth * dims.cols + col];
                        }
                        out_chunk[local_row * dims.cols + col] = acc;
                    }
                }
            });
        }
    });

    Ok(())
}

pub const GGUF_Q4_0_BLOCK_SIZE: usize = 32;
pub const GGUF_Q4_0_BLOCK_BYTES: usize = 18;
pub const GGUF_Q8_0_BLOCK_SIZE: usize = 32;
pub const GGUF_Q8_0_BLOCK_BYTES: usize = 34;

pub fn matmul_gguf_q4_0_f32(
    lhs_blocks: &[u8],
    rhs: &[f32],
    out: &mut [f32],
    dims: MatmulGgufF32Dims,
) -> KernelResult<()> {
    validate_matmul_gguf_f32(
        lhs_blocks,
        rhs,
        out,
        dims,
        GGUF_Q4_0_BLOCK_SIZE,
        GGUF_Q4_0_BLOCK_BYTES,
        "Q4_0",
    )?;

    for row in 0..dims.rows {
        for col in 0..dims.cols {
            out[row * dims.cols + col] = dot_gguf_q4_0_row_f32_col(lhs_blocks, rhs, row, col, dims);
        }
    }

    Ok(())
}

pub fn matmul_gguf_q4_0_f32_parallel(
    lhs_blocks: &[u8],
    rhs: &[f32],
    out: &mut [f32],
    dims: MatmulGgufF32Dims,
    config: ThreadPoolConfig,
) -> KernelResult<()> {
    validate_matmul_gguf_f32(
        lhs_blocks,
        rhs,
        out,
        dims,
        GGUF_Q4_0_BLOCK_SIZE,
        GGUF_Q4_0_BLOCK_BYTES,
        "Q4_0",
    )?;
    let plan = ParallelPlan::new(dims.rows, config)?;

    if plan.worker_count == 1 {
        return matmul_gguf_q4_0_f32(lhs_blocks, rhs, out, dims);
    }

    thread::scope(|scope| {
        for (chunk_index, out_chunk) in out.chunks_mut(plan.rows_per_worker * dims.cols).enumerate()
        {
            let row_start = chunk_index * plan.rows_per_worker;
            let chunk_rows = out_chunk.len() / dims.cols;
            scope.spawn(move || {
                for local_row in 0..chunk_rows {
                    let row = row_start + local_row;
                    for col in 0..dims.cols {
                        out_chunk[local_row * dims.cols + col] =
                            dot_gguf_q4_0_row_f32_col(lhs_blocks, rhs, row, col, dims);
                    }
                }
            });
        }
    });

    Ok(())
}

pub fn matmul_gguf_q8_0_f32(
    lhs_blocks: &[u8],
    rhs: &[f32],
    out: &mut [f32],
    dims: MatmulGgufF32Dims,
) -> KernelResult<()> {
    validate_matmul_gguf_f32(
        lhs_blocks,
        rhs,
        out,
        dims,
        GGUF_Q8_0_BLOCK_SIZE,
        GGUF_Q8_0_BLOCK_BYTES,
        "Q8_0",
    )?;

    for row in 0..dims.rows {
        for col in 0..dims.cols {
            out[row * dims.cols + col] = dot_gguf_q8_0_row_f32_col(lhs_blocks, rhs, row, col, dims);
        }
    }

    Ok(())
}

pub fn matmul_gguf_q8_0_f32_parallel(
    lhs_blocks: &[u8],
    rhs: &[f32],
    out: &mut [f32],
    dims: MatmulGgufF32Dims,
    config: ThreadPoolConfig,
) -> KernelResult<()> {
    validate_matmul_gguf_f32(
        lhs_blocks,
        rhs,
        out,
        dims,
        GGUF_Q8_0_BLOCK_SIZE,
        GGUF_Q8_0_BLOCK_BYTES,
        "Q8_0",
    )?;
    let plan = ParallelPlan::new(dims.rows, config)?;

    if plan.worker_count == 1 {
        return matmul_gguf_q8_0_f32(lhs_blocks, rhs, out, dims);
    }

    thread::scope(|scope| {
        for (chunk_index, out_chunk) in out.chunks_mut(plan.rows_per_worker * dims.cols).enumerate()
        {
            let row_start = chunk_index * plan.rows_per_worker;
            let chunk_rows = out_chunk.len() / dims.cols;
            scope.spawn(move || {
                for local_row in 0..chunk_rows {
                    let row = row_start + local_row;
                    for col in 0..dims.cols {
                        out_chunk[local_row * dims.cols + col] =
                            dot_gguf_q8_0_row_f32_col(lhs_blocks, rhs, row, col, dims);
                    }
                }
            });
        }
    });

    Ok(())
}

pub const Q6_K_BLOCK_SIZE: usize = 256;
pub const Q6_K_QL_BYTES: usize = 128;
pub const Q6_K_QH_BYTES: usize = 64;
pub const Q6_K_SCALE_BYTES: usize = 16;
pub const Q6_K_BLOCK_BYTES: usize = Q6_K_QL_BYTES + Q6_K_QH_BYTES + Q6_K_SCALE_BYTES + 2;

pub fn matmul_q6_k_f32(
    lhs_blocks: &[u8],
    rhs: &[f32],
    out: &mut [f32],
    dims: MatmulQ6KF32Dims,
) -> KernelResult<()> {
    validate_matmul_q6_k_f32(lhs_blocks, rhs, out, dims)?;

    for row in 0..dims.rows {
        for col in 0..dims.cols {
            out[row * dims.cols + col] = dot_q6_k_row_f32_col(lhs_blocks, rhs, row, col, dims);
        }
    }

    Ok(())
}

pub fn matmul_q6_k_f32_parallel(
    lhs_blocks: &[u8],
    rhs: &[f32],
    out: &mut [f32],
    dims: MatmulQ6KF32Dims,
    config: ThreadPoolConfig,
) -> KernelResult<()> {
    validate_matmul_q6_k_f32(lhs_blocks, rhs, out, dims)?;
    let plan = ParallelPlan::new(dims.rows, config)?;

    if plan.worker_count == 1 {
        return matmul_q6_k_f32(lhs_blocks, rhs, out, dims);
    }

    thread::scope(|scope| {
        for (chunk_index, out_chunk) in out.chunks_mut(plan.rows_per_worker * dims.cols).enumerate()
        {
            let row_start = chunk_index * plan.rows_per_worker;
            let chunk_rows = out_chunk.len() / dims.cols;
            scope.spawn(move || {
                for local_row in 0..chunk_rows {
                    let row = row_start + local_row;
                    for col in 0..dims.cols {
                        out_chunk[local_row * dims.cols + col] =
                            dot_q6_k_row_f32_col(lhs_blocks, rhs, row, col, dims);
                    }
                }
            });
        }
    });

    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MatmulQ8F32Dims {
    pub rows: usize,
    pub inner: usize,
    pub cols: usize,
    pub block_size: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MatmulQ4F32Dims {
    pub rows: usize,
    pub inner: usize,
    pub cols: usize,
    pub block_size: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MatmulGgufF32Dims {
    pub rows: usize,
    pub inner: usize,
    pub cols: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MatmulQ6KF32Dims {
    pub rows: usize,
    pub inner: usize,
    pub cols: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThreadPoolConfig {
    pub thread_count: usize,
    pub min_rows_per_thread: usize,
}

impl ThreadPoolConfig {
    pub const fn new(thread_count: usize) -> Self {
        Self {
            thread_count,
            min_rows_per_thread: 1,
        }
    }

    pub const fn with_min_rows_per_thread(mut self, min_rows_per_thread: usize) -> Self {
        self.min_rows_per_thread = min_rows_per_thread;
        self
    }
}

pub fn softmax_f32(input: &[f32], out: &mut [f32]) -> KernelResult<()> {
    ensure_same_len("out", input.len(), out.len())?;

    if input.is_empty() {
        return Err(KernelError::InvalidDimensions(
            "softmax input must not be empty",
        ));
    }

    let max = input.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !max.is_finite() {
        return Err(KernelError::InvalidInput(
            "softmax input must contain finite values",
        ));
    }

    let mut sum = 0.0;
    for (dst, value) in out.iter_mut().zip(input.iter()) {
        let exp = (*value - max).exp();
        *dst = exp;
        sum += exp;
    }

    if !sum.is_finite() || sum == 0.0 {
        return Err(KernelError::InvalidInput(
            "softmax normalization denominator is invalid",
        ));
    }

    for dst in out.iter_mut() {
        *dst /= sum;
    }

    Ok(())
}

pub fn softmax_rows_f32(
    input: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
) -> KernelResult<()> {
    if rows == 0 || cols == 0 {
        return Err(KernelError::InvalidDimensions(
            "softmax row dimensions must be greater than zero",
        ));
    }

    let len = checked_matrix_len(rows, cols)?;
    ensure_same_len("input", len, input.len())?;
    ensure_same_len("out", len, out.len())?;

    for (input_row, out_row) in input.chunks_exact(cols).zip(out.chunks_exact_mut(cols)) {
        softmax_f32(input_row, out_row)?;
    }

    Ok(())
}

pub fn rms_norm_f32(
    input: &[f32],
    weight: &[f32],
    out: &mut [f32],
    rows: usize,
    cols: usize,
    epsilon: f32,
) -> KernelResult<()> {
    if rows == 0 || cols == 0 {
        return Err(KernelError::InvalidDimensions(
            "rms_norm dimensions must be greater than zero",
        ));
    }

    if epsilon < 0.0 || !epsilon.is_finite() {
        return Err(KernelError::InvalidInput(
            "rms_norm epsilon must be finite and non-negative",
        ));
    }

    let len = checked_matrix_len(rows, cols)?;
    ensure_same_len("input", len, input.len())?;
    ensure_same_len("weight", cols, weight.len())?;
    ensure_same_len("out", len, out.len())?;

    for row in 0..rows {
        let row_start = row * cols;
        let row_input = &input[row_start..row_start + cols];
        let row_out = &mut out[row_start..row_start + cols];

        let mean_square = row_input.iter().map(|value| value * value).sum::<f32>() / cols as f32;
        let scale = (mean_square + epsilon).sqrt().recip();

        for ((dst, value), gain) in row_out.iter_mut().zip(row_input.iter()).zip(weight.iter()) {
            *dst = *value * scale * *gain;
        }
    }

    Ok(())
}

fn checked_matrix_len(rows: usize, cols: usize) -> KernelResult<usize> {
    rows.checked_mul(cols)
        .ok_or(KernelError::InvalidDimensions("matrix length overflow"))
}

fn validate_matmul_f32(
    lhs: &[f32],
    rhs: &[f32],
    out: &mut [f32],
    rows: usize,
    inner: usize,
    cols: usize,
) -> KernelResult<()> {
    if rows == 0 || inner == 0 || cols == 0 {
        return Err(KernelError::InvalidDimensions(
            "matmul dimensions must be greater than zero",
        ));
    }

    let lhs_len = checked_matrix_len(rows, inner)?;
    let rhs_len = checked_matrix_len(inner, cols)?;
    let out_len = checked_matrix_len(rows, cols)?;

    ensure_same_len("lhs", lhs_len, lhs.len())?;
    ensure_same_len("rhs", rhs_len, rhs.len())?;
    ensure_same_len("out", out_len, out.len())?;

    Ok(())
}

fn validate_matmul_q8_f32(
    lhs_values: &[i8],
    lhs_scales: &[f32],
    rhs: &[f32],
    out: &mut [f32],
    dims: MatmulQ8F32Dims,
) -> KernelResult<()> {
    if dims.rows == 0 || dims.inner == 0 || dims.cols == 0 || dims.block_size == 0 {
        return Err(KernelError::InvalidDimensions(
            "matmul_q8_f32 dimensions and block_size must be greater than zero",
        ));
    }

    let lhs_len = checked_matrix_len(dims.rows, dims.inner)?;
    let rhs_len = checked_matrix_len(dims.inner, dims.cols)?;
    let out_len = checked_matrix_len(dims.rows, dims.cols)?;
    let expected_scale_len = lhs_len.div_ceil(dims.block_size);

    ensure_same_len("lhs_values", lhs_len, lhs_values.len())?;
    ensure_same_len("lhs_scales", expected_scale_len, lhs_scales.len())?;
    ensure_same_len("rhs", rhs_len, rhs.len())?;
    ensure_same_len("out", out_len, out.len())?;

    for scale in lhs_scales {
        if !scale.is_finite() {
            return Err(KernelError::InvalidInput(
                "matmul_q8_f32 scales must be finite",
            ));
        }
    }

    Ok(())
}

fn validate_matmul_q4_f32(
    lhs_packed_values: &[u8],
    lhs_scales: &[f32],
    rhs: &[f32],
    out: &mut [f32],
    dims: MatmulQ4F32Dims,
) -> KernelResult<()> {
    if dims.rows == 0 || dims.inner == 0 || dims.cols == 0 || dims.block_size == 0 {
        return Err(KernelError::InvalidDimensions(
            "matmul_q4_f32 dimensions and block_size must be greater than zero",
        ));
    }

    let lhs_len = checked_matrix_len(dims.rows, dims.inner)?;
    let rhs_len = checked_matrix_len(dims.inner, dims.cols)?;
    let out_len = checked_matrix_len(dims.rows, dims.cols)?;
    let expected_packed_len = lhs_len.div_ceil(2);
    let expected_scale_len = lhs_len.div_ceil(dims.block_size);

    ensure_same_len(
        "lhs_packed_values",
        expected_packed_len,
        lhs_packed_values.len(),
    )?;
    ensure_same_len("lhs_scales", expected_scale_len, lhs_scales.len())?;
    ensure_same_len("rhs", rhs_len, rhs.len())?;
    ensure_same_len("out", out_len, out.len())?;

    for scale in lhs_scales {
        if !scale.is_finite() {
            return Err(KernelError::InvalidInput(
                "matmul_q4_f32 scales must be finite",
            ));
        }
    }

    Ok(())
}

fn validate_matmul_q6_k_f32(
    lhs_blocks: &[u8],
    rhs: &[f32],
    out: &mut [f32],
    dims: MatmulQ6KF32Dims,
) -> KernelResult<()> {
    if dims.rows == 0 || dims.inner == 0 || dims.cols == 0 {
        return Err(KernelError::InvalidDimensions(
            "matmul_q6_k_f32 dimensions must be greater than zero",
        ));
    }

    let lhs_len = checked_matrix_len(dims.rows, dims.inner)?;
    let rhs_len = checked_matrix_len(dims.inner, dims.cols)?;
    let out_len = checked_matrix_len(dims.rows, dims.cols)?;
    let expected_block_len = lhs_len
        .div_ceil(Q6_K_BLOCK_SIZE)
        .checked_mul(Q6_K_BLOCK_BYTES)
        .ok_or(KernelError::InvalidDimensions("Q6_K block length overflow"))?;

    ensure_same_len("lhs_blocks", expected_block_len, lhs_blocks.len())?;
    ensure_same_len("rhs", rhs_len, rhs.len())?;
    ensure_same_len("out", out_len, out.len())?;

    Ok(())
}

fn validate_matmul_gguf_f32(
    lhs_blocks: &[u8],
    rhs: &[f32],
    out: &mut [f32],
    dims: MatmulGgufF32Dims,
    block_size: usize,
    block_bytes: usize,
    format: &'static str,
) -> KernelResult<()> {
    if dims.rows == 0 || dims.inner == 0 || dims.cols == 0 {
        return Err(KernelError::InvalidDimensions(
            "matmul_gguf_f32 dimensions must be greater than zero",
        ));
    }

    let lhs_len = checked_matrix_len(dims.rows, dims.inner)?;
    let rhs_len = checked_matrix_len(dims.inner, dims.cols)?;
    let out_len = checked_matrix_len(dims.rows, dims.cols)?;
    let expected_block_len = lhs_len
        .div_ceil(block_size)
        .checked_mul(block_bytes)
        .ok_or(KernelError::InvalidDimensions(
            "GGUF quantized block length overflow",
        ))?;

    ensure_same_len("lhs_blocks", expected_block_len, lhs_blocks.len())?;
    ensure_same_len("rhs", rhs_len, rhs.len())?;
    ensure_same_len("out", out_len, out.len())?;
    if lhs_blocks.is_empty() {
        return Err(KernelError::InvalidInput(format));
    }

    Ok(())
}

fn ensure_same_len(argument: &'static str, expected: usize, actual: usize) -> KernelResult<()> {
    if expected == actual {
        Ok(())
    } else {
        Err(KernelError::LengthMismatch {
            argument,
            expected,
            actual,
        })
    }
}

pub fn unpack_q6_k_value(blocks: &[u8], index: usize) -> f32 {
    let block_index = index / Q6_K_BLOCK_SIZE;
    let local_index = index % Q6_K_BLOCK_SIZE;
    let block_offset = block_index * Q6_K_BLOCK_BYTES;
    let block = &blocks[block_offset..block_offset + Q6_K_BLOCK_BYTES];
    unpack_q6_k_block_value(block, local_index)
}

fn dot_q6_k_row_f32_col(
    lhs_blocks: &[u8],
    rhs: &[f32],
    row: usize,
    col: usize,
    dims: MatmulQ6KF32Dims,
) -> f32 {
    let mut acc = 0.0;
    let row_start = row * dims.inner;
    let mut depth = 0usize;

    while depth < dims.inner {
        let lhs_index = row_start + depth;
        let block_index = lhs_index / Q6_K_BLOCK_SIZE;
        let block_offset = block_index * Q6_K_BLOCK_BYTES;
        let block = &lhs_blocks[block_offset..block_offset + Q6_K_BLOCK_BYTES];
        let local_start = lhs_index % Q6_K_BLOCK_SIZE;
        let local_count = (Q6_K_BLOCK_SIZE - local_start).min(dims.inner - depth);

        for local_offset in 0..local_count {
            let lhs = unpack_q6_k_block_value(block, local_start + local_offset);
            acc += lhs * rhs[(depth + local_offset) * dims.cols + col];
        }

        depth += local_count;
    }

    acc
}

fn dot_gguf_q4_0_row_f32_col(
    lhs_blocks: &[u8],
    rhs: &[f32],
    row: usize,
    col: usize,
    dims: MatmulGgufF32Dims,
) -> f32 {
    let mut acc = 0.0;
    let row_start = row * dims.inner;
    let mut depth = 0usize;

    while depth < dims.inner {
        let lhs_index = row_start + depth;
        let block_index = lhs_index / GGUF_Q4_0_BLOCK_SIZE;
        let block_offset = block_index * GGUF_Q4_0_BLOCK_BYTES;
        let block = &lhs_blocks[block_offset..block_offset + GGUF_Q4_0_BLOCK_BYTES];
        let local_start = lhs_index % GGUF_Q4_0_BLOCK_SIZE;
        let local_count = (GGUF_Q4_0_BLOCK_SIZE - local_start).min(dims.inner - depth);
        let delta = f16_to_f32(u16::from_le_bytes(
            block[0..2].try_into().expect("slice length is 2"),
        ));

        for local_offset in 0..local_count {
            let local_index = local_start + local_offset;
            let packed = block[2 + local_index / 2];
            let nibble = if local_index.is_multiple_of(2) {
                packed & 0x0f
            } else {
                packed >> 4
            };
            let lhs = (i32::from(nibble) - 8) as f32 * delta;
            acc += lhs * rhs[(depth + local_offset) * dims.cols + col];
        }

        depth += local_count;
    }

    acc
}

fn dot_gguf_q8_0_row_f32_col(
    lhs_blocks: &[u8],
    rhs: &[f32],
    row: usize,
    col: usize,
    dims: MatmulGgufF32Dims,
) -> f32 {
    let mut acc = 0.0;
    let row_start = row * dims.inner;
    let mut depth = 0usize;

    while depth < dims.inner {
        let lhs_index = row_start + depth;
        let block_index = lhs_index / GGUF_Q8_0_BLOCK_SIZE;
        let block_offset = block_index * GGUF_Q8_0_BLOCK_BYTES;
        let block = &lhs_blocks[block_offset..block_offset + GGUF_Q8_0_BLOCK_BYTES];
        let local_start = lhs_index % GGUF_Q8_0_BLOCK_SIZE;
        let local_count = (GGUF_Q8_0_BLOCK_SIZE - local_start).min(dims.inner - depth);
        let delta = f16_to_f32(u16::from_le_bytes(
            block[0..2].try_into().expect("slice length is 2"),
        ));

        for local_offset in 0..local_count {
            let local_index = local_start + local_offset;
            let quantized = i8::from_le_bytes([block[2 + local_index]]);
            let lhs = quantized as f32 * delta;
            acc += lhs * rhs[(depth + local_offset) * dims.cols + col];
        }

        depth += local_count;
    }

    acc
}

fn unpack_q6_k_block_value(block: &[u8], local_index: usize) -> f32 {
    let ql = &block[..Q6_K_QL_BYTES];
    let qh = &block[Q6_K_QL_BYTES..Q6_K_QL_BYTES + Q6_K_QH_BYTES];
    let scales =
        &block[Q6_K_QL_BYTES + Q6_K_QH_BYTES..Q6_K_QL_BYTES + Q6_K_QH_BYTES + Q6_K_SCALE_BYTES];
    let delta = f16_to_f32(u16::from_le_bytes(
        block[Q6_K_QL_BYTES + Q6_K_QH_BYTES + Q6_K_SCALE_BYTES..Q6_K_BLOCK_BYTES]
            .try_into()
            .expect("slice length is 2"),
    ));
    let low = q6_k_low_nibble(ql, local_index);
    let high = q6_k_high_bits(qh, local_index);
    let quantized = i16::from(low | (high << 4)) - 32;
    let scale = i8::from_le_bytes([scales[local_index / 16]]) as f32;

    delta * scale * f32::from(quantized)
}

fn q6_k_low_nibble(ql: &[u8], local_index: usize) -> u8 {
    let group = local_index / 32;
    let offset = local_index % 32;
    let byte_index = match group {
        0 | 2 => offset,
        1 | 3 => 32 + offset,
        4 | 6 => 64 + offset,
        5 | 7 => 96 + offset,
        _ => unreachable!("Q6_K local index is always below 256"),
    };
    if matches!(group, 0 | 1 | 4 | 5) {
        ql[byte_index] & 0x0f
    } else {
        ql[byte_index] >> 4
    }
}

fn q6_k_high_bits(qh: &[u8], local_index: usize) -> u8 {
    let group = local_index / 32;
    let offset = local_index % 32;
    let byte_index = if group < 4 { offset } else { 32 + offset };
    let shift = (group % 4) * 2;
    (qh[byte_index] >> shift) & 0x03
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exponent = (bits >> 10) & 0x1f;
    let fraction = bits & 0x03ff;

    let f32_bits = match exponent {
        0 => {
            if fraction == 0 {
                sign
            } else {
                let mut mantissa = fraction as u32;
                let mut exponent = -14i32;
                while mantissa & 0x0400 == 0 {
                    mantissa <<= 1;
                    exponent -= 1;
                }
                mantissa &= 0x03ff;
                let exponent_bits = ((exponent + 127) as u32) << 23;
                sign | exponent_bits | (mantissa << 13)
            }
        }
        0x1f => sign | 0x7f80_0000 | ((fraction as u32) << 13),
        _ => {
            let exponent_bits = ((i32::from(exponent) - 15 + 127) as u32) << 23;
            sign | exponent_bits | ((fraction as u32) << 13)
        }
    };

    f32::from_bits(f32_bits)
}

fn unpack_q4_value(packed_values: &[u8], index: usize) -> i8 {
    let byte = packed_values[index / 2];
    let nibble = if index.is_multiple_of(2) {
        byte & 0x0f
    } else {
        byte >> 4
    };

    if nibble >= 8 {
        nibble as i8 - 16
    } else {
        nibble as i8
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ParallelPlan {
    worker_count: usize,
    rows_per_worker: usize,
}

impl ParallelPlan {
    fn new(rows: usize, config: ThreadPoolConfig) -> KernelResult<Self> {
        if config.thread_count == 0 || config.min_rows_per_thread == 0 {
            return Err(KernelError::InvalidInput(
                "thread_count and min_rows_per_thread must be greater than zero",
            ));
        }

        let capped_workers = config.thread_count.min(rows);
        let max_workers_by_grain = rows.div_ceil(config.min_rows_per_thread).max(1);
        let worker_count = capped_workers.min(max_workers_by_grain).max(1);
        let rows_per_worker = rows.div_ceil(worker_count);

        Ok(Self {
            worker_count,
            rows_per_worker,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (left, right) in actual.iter().zip(expected.iter()) {
            assert!(
                (*left - *right).abs() < 1.0e-5,
                "actual={actual:?}, expected={expected:?}"
            );
        }
    }

    #[test]
    fn add_and_mul_are_elementwise() {
        let lhs = [1.0, 2.0, 3.0];
        let rhs = [4.0, 5.0, 6.0];
        let mut out = [0.0; 3];

        add_f32(&lhs, &rhs, &mut out).unwrap();
        assert_close(&out, &[5.0, 7.0, 9.0]);

        mul_f32(&lhs, &rhs, &mut out).unwrap();
        assert_close(&out, &[4.0, 10.0, 18.0]);
    }

    #[test]
    fn matmul_uses_row_major_layout() {
        let lhs = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let rhs = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
        let mut out = [0.0; 4];

        matmul_f32(&lhs, &rhs, &mut out, 2, 3, 2).unwrap();

        assert_close(&out, &[58.0, 64.0, 139.0, 154.0]);
    }

    #[test]
    fn matmul_f32_parallel_matches_scalar() {
        let rows = 7;
        let inner = 5;
        let cols = 4;
        let lhs = pattern(rows * inner, 0.17, -0.4);
        let rhs = pattern(inner * cols, -0.11, 0.3);
        let mut scalar = vec![0.0; rows * cols];
        let mut parallel = vec![0.0; rows * cols];

        matmul_f32(&lhs, &rhs, &mut scalar, rows, inner, cols).unwrap();
        matmul_f32_parallel(
            &lhs,
            &rhs,
            &mut parallel,
            rows,
            inner,
            cols,
            ThreadPoolConfig::new(3),
        )
        .unwrap();

        assert_close(&parallel, &scalar);
    }

    #[test]
    fn matmul_q8_f32_dequantizes_on_the_fly() {
        let lhs_values = [1, 2, 3, 4, 5, 6];
        let lhs_scales = [1.0];
        let rhs = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
        let mut out = [0.0; 4];

        matmul_q8_f32(
            &lhs_values,
            &lhs_scales,
            &rhs,
            &mut out,
            MatmulQ8F32Dims {
                rows: 2,
                inner: 3,
                cols: 2,
                block_size: 6,
            },
        )
        .unwrap();

        assert_close(&out, &[58.0, 64.0, 139.0, 154.0]);
    }

    #[test]
    fn matmul_q8_f32_parallel_matches_scalar() {
        let rows = 9usize;
        let inner = 5usize;
        let cols = 3usize;
        let lhs_values = (0..rows * inner)
            .map(|index| (index as i8 % 11) - 5)
            .collect::<Vec<_>>();
        let lhs_scales = vec![0.25; (rows * inner).div_ceil(4)];
        let rhs = pattern(inner * cols, 0.07, -0.2);
        let dims = MatmulQ8F32Dims {
            rows,
            inner,
            cols,
            block_size: 4,
        };
        let mut scalar = vec![0.0; rows * cols];
        let mut parallel = vec![0.0; rows * cols];

        matmul_q8_f32(&lhs_values, &lhs_scales, &rhs, &mut scalar, dims).unwrap();
        matmul_q8_f32_parallel(
            &lhs_values,
            &lhs_scales,
            &rhs,
            &mut parallel,
            dims,
            ThreadPoolConfig::new(4),
        )
        .unwrap();

        assert_close(&parallel, &scalar);
    }

    #[test]
    fn matmul_q4_f32_dequantizes_on_the_fly() {
        let lhs_packed_values = [pack_q4_pair(1, 2), pack_q4_pair(3, 4), pack_q4_pair(5, 6)];
        let lhs_scales = [1.0];
        let rhs = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
        let mut out = [0.0; 4];

        matmul_q4_f32(
            &lhs_packed_values,
            &lhs_scales,
            &rhs,
            &mut out,
            MatmulQ4F32Dims {
                rows: 2,
                inner: 3,
                cols: 2,
                block_size: 6,
            },
        )
        .unwrap();

        assert_close(&out, &[58.0, 64.0, 139.0, 154.0]);
    }

    #[test]
    fn matmul_q4_f32_parallel_matches_scalar() {
        let rows = 8usize;
        let inner = 5usize;
        let cols = 3usize;
        let unpacked = (0..rows * inner)
            .map(|index| (index as i8 % 15) - 7)
            .collect::<Vec<_>>();
        let lhs_packed_values = unpacked
            .chunks(2)
            .map(|chunk| pack_q4_pair(chunk[0], chunk.get(1).copied().unwrap_or(0)))
            .collect::<Vec<_>>();
        let lhs_scales = vec![0.125; (rows * inner).div_ceil(4)];
        let rhs = pattern(inner * cols, 0.09, 0.1);
        let dims = MatmulQ4F32Dims {
            rows,
            inner,
            cols,
            block_size: 4,
        };
        let mut scalar = vec![0.0; rows * cols];
        let mut parallel = vec![0.0; rows * cols];

        matmul_q4_f32(&lhs_packed_values, &lhs_scales, &rhs, &mut scalar, dims).unwrap();
        matmul_q4_f32_parallel(
            &lhs_packed_values,
            &lhs_scales,
            &rhs,
            &mut parallel,
            dims,
            ThreadPoolConfig::new(4),
        )
        .unwrap();

        assert_close(&parallel, &scalar);
    }

    #[test]
    fn matmul_gguf_q4_0_f32_matches_dequantized_f32() {
        let rows = 5usize;
        let inner = 37usize;
        let cols = 3usize;
        let quantized = (0..rows * inner)
            .map(|index| (index % 15) as i8 - 7)
            .collect::<Vec<_>>();
        let lhs_blocks = gguf_q4_0_blocks(&quantized, f32_to_fixture_f16(0.5));
        let lhs = quantized
            .iter()
            .map(|value| *value as f32 * 0.5)
            .collect::<Vec<_>>();
        let rhs = pattern(inner * cols, 0.09, -0.2);
        let mut expected = vec![0.0; rows * cols];
        let mut actual = vec![0.0; rows * cols];
        let mut parallel = vec![0.0; rows * cols];
        let dims = MatmulGgufF32Dims { rows, inner, cols };

        matmul_f32(&lhs, &rhs, &mut expected, rows, inner, cols).unwrap();
        matmul_gguf_q4_0_f32(&lhs_blocks, &rhs, &mut actual, dims).unwrap();
        matmul_gguf_q4_0_f32_parallel(
            &lhs_blocks,
            &rhs,
            &mut parallel,
            dims,
            ThreadPoolConfig::new(3),
        )
        .unwrap();

        assert_close(&actual, &expected);
        assert_close(&parallel, &expected);
    }

    #[test]
    fn matmul_gguf_q8_0_f32_matches_dequantized_f32() {
        let rows = 6usize;
        let inner = 35usize;
        let cols = 4usize;
        let quantized = (0..rows * inner)
            .map(|index| (index % 31) as i8 - 15)
            .collect::<Vec<_>>();
        let lhs_blocks = gguf_q8_0_blocks(&quantized, f32_to_fixture_f16(0.25));
        let lhs = quantized
            .iter()
            .map(|value| *value as f32 * 0.25)
            .collect::<Vec<_>>();
        let rhs = pattern(inner * cols, -0.04, 0.3);
        let mut expected = vec![0.0; rows * cols];
        let mut actual = vec![0.0; rows * cols];
        let mut parallel = vec![0.0; rows * cols];
        let dims = MatmulGgufF32Dims { rows, inner, cols };

        matmul_f32(&lhs, &rhs, &mut expected, rows, inner, cols).unwrap();
        matmul_gguf_q8_0_f32(&lhs_blocks, &rhs, &mut actual, dims).unwrap();
        matmul_gguf_q8_0_f32_parallel(
            &lhs_blocks,
            &rhs,
            &mut parallel,
            dims,
            ThreadPoolConfig::new(4),
        )
        .unwrap();

        assert_close(&actual, &expected);
        assert_close(&parallel, &expected);
    }

    fn pack_q4_pair(first: i8, second: i8) -> u8 {
        ((second as u8 & 0x0f) << 4) | (first as u8 & 0x0f)
    }

    fn gguf_q4_0_blocks(values: &[i8], delta: u16) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(values.len().div_ceil(32) * GGUF_Q4_0_BLOCK_BYTES);
        for chunk in values.chunks(32) {
            bytes.extend_from_slice(&delta.to_le_bytes());
            for pair_index in 0..16 {
                let first = chunk
                    .get(pair_index * 2)
                    .copied()
                    .map(encode_gguf_q4_0_nibble)
                    .unwrap_or(8);
                let second = chunk
                    .get(pair_index * 2 + 1)
                    .copied()
                    .map(encode_gguf_q4_0_nibble)
                    .unwrap_or(8);
                bytes.push(first | (second << 4));
            }
        }
        bytes
    }

    fn gguf_q8_0_blocks(values: &[i8], delta: u16) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(values.len().div_ceil(32) * GGUF_Q8_0_BLOCK_BYTES);
        for chunk in values.chunks(32) {
            bytes.extend_from_slice(&delta.to_le_bytes());
            for index in 0..32 {
                bytes.push(chunk.get(index).copied().unwrap_or(0) as u8);
            }
        }
        bytes
    }

    fn encode_gguf_q4_0_nibble(value: i8) -> u8 {
        (i16::from(value) + 8).clamp(0, 15) as u8
    }

    fn f32_to_fixture_f16(value: f32) -> u16 {
        match value {
            0.25 => 0x3400,
            0.5 => 0x3800,
            _ => unreachable!("fixture only encodes simple f16 values"),
        }
    }

    fn pattern(len: usize, scale: f32, offset: f32) -> Vec<f32> {
        (0..len)
            .map(|index| {
                let centered = (index % 13) as f32 - 6.0;
                offset + centered * scale
            })
            .collect()
    }

    #[test]
    fn softmax_normalizes_each_row() {
        let input = [1.0, 2.0, 3.0, 1.0, 1.0, 1.0];
        let mut out = [0.0; 6];

        softmax_rows_f32(&input, &mut out, 2, 3).unwrap();

        assert_close(&out[3..], &[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]);
        assert!((out[0] + out[1] + out[2] - 1.0).abs() < 1.0e-6);
    }

    #[test]
    fn rms_norm_scales_rows() {
        let input = [3.0, 4.0];
        let weight = [1.0, 2.0];
        let mut out = [0.0; 2];

        rms_norm_f32(&input, &weight, &mut out, 1, 2, 0.0).unwrap();

        let mean_square = (9.0_f32 + 16.0) / 2.0;
        let scale = mean_square.sqrt().recip();
        assert_close(&out, &[3.0 * scale, 4.0 * scale * 2.0]);
    }
}
