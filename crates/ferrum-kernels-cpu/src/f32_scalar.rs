use crate::{KernelError, KernelResult};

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
