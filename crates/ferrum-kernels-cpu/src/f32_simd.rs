use crate::{matmul_f32, KernelError, KernelResult};
use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdBackend {
    Scalar,
    Avx2Fma,
}

impl fmt::Display for SimdBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Scalar => f.write_str("scalar"),
            Self::Avx2Fma => f.write_str("avx2-fma"),
        }
    }
}

pub fn matmul_f32_auto(
    lhs: &[f32],
    rhs: &[f32],
    out: &mut [f32],
    rows: usize,
    inner: usize,
    cols: usize,
) -> KernelResult<SimdBackend> {
    validate_matmul_f32(lhs, rhs, out, rows, inner, cols)?;

    if matmul_f32_avx2_available() {
        matmul_f32_avx2_fma_validated(lhs, rhs, out, rows, inner, cols)?;
        Ok(SimdBackend::Avx2Fma)
    } else {
        matmul_f32(lhs, rhs, out, rows, inner, cols)?;
        Ok(SimdBackend::Scalar)
    }
}

pub fn matmul_f32_avx2_fma(
    lhs: &[f32],
    rhs: &[f32],
    out: &mut [f32],
    rows: usize,
    inner: usize,
    cols: usize,
) -> KernelResult<()> {
    validate_matmul_f32(lhs, rhs, out, rows, inner, cols)?;

    if !matmul_f32_avx2_available() {
        return Err(KernelError::InvalidInput(
            "AVX2/FMA matmul is not available on this CPU",
        ));
    }

    matmul_f32_avx2_fma_validated(lhs, rhs, out, rows, inner, cols)
}

#[cfg(target_arch = "x86_64")]
pub fn matmul_f32_avx2_available() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

#[cfg(not(target_arch = "x86_64"))]
pub fn matmul_f32_avx2_available() -> bool {
    false
}

fn matmul_f32_avx2_fma_validated(
    lhs: &[f32],
    rhs: &[f32],
    out: &mut [f32],
    rows: usize,
    inner: usize,
    cols: usize,
) -> KernelResult<()> {
    #[cfg(target_arch = "x86_64")]
    {
        let rhs_transposed = transpose_rhs(rhs, inner, cols);
        // SAFETY: The caller has validated all slice lengths for the matrix
        // dimensions, the runtime feature check has confirmed AVX2/FMA support,
        // and the kernel only uses unaligned in-bounds loads over those slices.
        unsafe {
            matmul_f32_avx2_fma_impl(lhs, &rhs_transposed, out, rows, inner, cols);
        }
        Ok(())
    }

    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (lhs, rhs, out, rows, inner, cols);
        Err(KernelError::InvalidInput(
            "AVX2/FMA matmul is only compiled on x86_64 targets",
        ))
    }
}

fn transpose_rhs(rhs: &[f32], inner: usize, cols: usize) -> Vec<f32> {
    let mut transposed = vec![0.0; rhs.len()];
    for depth in 0..inner {
        for col in 0..cols {
            transposed[col * inner + depth] = rhs[depth * cols + col];
        }
    }
    transposed
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[target_feature(enable = "fma")]
unsafe fn matmul_f32_avx2_fma_impl(
    lhs: &[f32],
    rhs_transposed: &[f32],
    out: &mut [f32],
    rows: usize,
    inner: usize,
    cols: usize,
) {
    for row in 0..rows {
        let lhs_offset = row * inner;
        for col in 0..cols {
            let rhs_offset = col * inner;
            // SAFETY: Offsets are derived from validated matrix dimensions and
            // `inner` is the exact row length for both contiguous dot operands.
            out[row * cols + col] = unsafe {
                dot_f32_avx2_fma(
                    lhs.as_ptr().add(lhs_offset),
                    rhs_transposed.as_ptr().add(rhs_offset),
                    inner,
                )
            };
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[target_feature(enable = "fma")]
unsafe fn dot_f32_avx2_fma(lhs: *const f32, rhs: *const f32, len: usize) -> f32 {
    use std::arch::x86_64::{
        __m256, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_setzero_ps, _mm256_storeu_ps,
    };

    let mut index = 0;
    let mut acc: __m256 = _mm256_setzero_ps();

    while index + 8 <= len {
        // SAFETY: The loop guard guarantees eight readable f32 values from each
        // pointer. `_mm256_loadu_ps` accepts unaligned addresses.
        let lhs_values = unsafe { _mm256_loadu_ps(lhs.add(index)) };
        let rhs_values = unsafe { _mm256_loadu_ps(rhs.add(index)) };
        acc = _mm256_fmadd_ps(lhs_values, rhs_values, acc);
        index += 8;
    }

    let mut lanes = [0.0; 8];
    // SAFETY: `lanes` has exactly eight f32 slots for the AVX register.
    unsafe {
        _mm256_storeu_ps(lanes.as_mut_ptr(), acc);
    }
    let mut sum = lanes.iter().sum::<f32>();

    while index < len {
        // SAFETY: Tail index remains below the validated dot-product length.
        sum += unsafe { *lhs.add(index) * *rhs.add(index) };
        index += 1;
    }

    sum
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

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (left, right) in actual.iter().zip(expected.iter()) {
            assert!(
                (*left - *right).abs() < 1.0e-4,
                "actual={actual:?}, expected={expected:?}"
            );
        }
    }

    #[test]
    fn auto_matmul_matches_scalar() {
        let rows = 5;
        let inner = 17;
        let cols = 6;
        let lhs = pattern(rows * inner, 0.037, -0.4);
        let rhs = pattern(inner * cols, -0.019, 0.2);
        let mut scalar = vec![0.0; rows * cols];
        let mut auto = vec![0.0; rows * cols];

        matmul_f32(&lhs, &rhs, &mut scalar, rows, inner, cols).unwrap();
        let backend = matmul_f32_auto(&lhs, &rhs, &mut auto, rows, inner, cols).unwrap();

        assert!(matches!(
            backend,
            SimdBackend::Scalar | SimdBackend::Avx2Fma
        ));
        assert_close(&auto, &scalar);
    }

    #[test]
    fn avx2_fma_matmul_matches_scalar_when_available() {
        if !matmul_f32_avx2_available() {
            return;
        }

        let rows = 4;
        let inner = 21;
        let cols = 7;
        let lhs = pattern(rows * inner, 0.021, -0.3);
        let rhs = pattern(inner * cols, 0.011, 0.1);
        let mut scalar = vec![0.0; rows * cols];
        let mut simd = vec![0.0; rows * cols];

        matmul_f32(&lhs, &rhs, &mut scalar, rows, inner, cols).unwrap();
        matmul_f32_avx2_fma(&lhs, &rhs, &mut simd, rows, inner, cols).unwrap();

        assert_close(&simd, &scalar);
    }

    fn pattern(len: usize, scale: f32, offset: f32) -> Vec<f32> {
        (0..len)
            .map(|index| {
                let centered = (index % 19) as f32 - 9.0;
                offset + centered * scale
            })
            .collect()
    }
}
