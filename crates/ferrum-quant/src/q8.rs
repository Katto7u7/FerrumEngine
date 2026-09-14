use crate::{QuantError, QuantResult};
use ferrum_kernels_cpu::{matmul_q8_f32_parallel, MatmulQ8F32Dims, ThreadPoolConfig};
use ferrum_tensor::{Shape, Tensor};
use std::mem::size_of;

pub const DEFAULT_Q8_BLOCK_SIZE: usize = 32;

#[derive(Debug, Clone, PartialEq)]
pub struct Q8Tensor {
    shape: Shape,
    block_size: usize,
    values: Vec<i8>,
    scales: Vec<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuantizationReport {
    pub elements: usize,
    pub f32_bytes: usize,
    pub q8_bytes: usize,
    pub compression_ratio: f32,
    pub mean_squared_error: f32,
    pub max_abs_error: f32,
}

impl Q8Tensor {
    pub fn quantize(tensor: &Tensor, block_size: usize) -> QuantResult<Self> {
        if block_size == 0 {
            return Err(QuantError::InvalidBlockSize);
        }

        let mut values = Vec::with_capacity(tensor.as_slice().len());
        let mut scales = Vec::with_capacity(tensor.as_slice().len().div_ceil(block_size));

        for chunk in tensor.as_slice().chunks(block_size) {
            let mut max_abs = 0.0_f32;
            for value in chunk {
                if !value.is_finite() {
                    return Err(QuantError::NonFiniteInput {
                        index: values.len(),
                        value: *value,
                    });
                }
                max_abs = max_abs.max(value.abs());
            }

            let scale = if max_abs == 0.0 { 1.0 } else { max_abs / 127.0 };
            scales.push(scale);

            for value in chunk {
                let quantized = (*value / scale).round().clamp(-127.0, 127.0) as i8;
                values.push(quantized);
            }
        }

        Self::from_parts(tensor.shape().clone(), block_size, values, scales)
    }

    pub fn from_parts(
        shape: Shape,
        block_size: usize,
        values: Vec<i8>,
        scales: Vec<f32>,
    ) -> QuantResult<Self> {
        if block_size == 0 {
            return Err(QuantError::InvalidBlockSize);
        }

        let expected_values = shape.num_elements();
        if values.len() != expected_values {
            return Err(QuantError::InvalidValueLength {
                expected: expected_values,
                actual: values.len(),
            });
        }

        let expected_scales = values.len().div_ceil(block_size);
        if scales.len() != expected_scales {
            return Err(QuantError::InvalidScaleLength {
                expected: expected_scales,
                actual: scales.len(),
            });
        }

        for (index, scale) in scales.iter().copied().enumerate() {
            if !scale.is_finite() || scale == 0.0 {
                return Err(QuantError::InvalidScale {
                    index,
                    value: scale,
                });
            }
        }

        Ok(Self {
            shape,
            block_size,
            values,
            scales,
        })
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    pub fn values(&self) -> &[i8] {
        &self.values
    }

    pub fn scales(&self) -> &[f32] {
        &self.scales
    }

    pub fn q8_bytes(&self) -> usize {
        self.values.len() * size_of::<i8>() + self.scales.len() * size_of::<f32>()
    }

    pub fn f32_bytes(&self) -> usize {
        self.values.len() * size_of::<f32>()
    }

    pub fn compression_ratio(&self) -> f32 {
        self.f32_bytes() as f32 / self.q8_bytes() as f32
    }

    pub fn dequantize(&self) -> QuantResult<Tensor> {
        let mut data = Vec::with_capacity(self.values.len());

        for (index, value) in self.values.iter().copied().enumerate() {
            let block = index / self.block_size;
            data.push(value as f32 * self.scales[block]);
        }

        Ok(Tensor::from_vec(self.shape.clone(), data)?)
    }

    pub fn dequantize_row(&self, row: usize) -> QuantResult<Vec<f32>> {
        ensure_rank(self.shape.dims(), 2)?;
        let rows = self.shape.dims()[0];
        let cols = self.shape.dims()[1];
        if row >= rows {
            return Err(QuantError::IndexOutOfBounds {
                index: row,
                len: rows,
            });
        }

        let start = row * cols;
        Ok((start..start + cols)
            .map(|index| self.values[index] as f32 * self.scales[index / self.block_size])
            .collect())
    }

    pub fn quality_report(&self, original: &Tensor) -> QuantResult<QuantizationReport> {
        ensure_same_shape(self.shape.dims(), original.shape().dims())?;
        let dequantized = self.dequantize()?;
        let mut squared_error = 0.0;
        let mut max_abs_error = 0.0_f32;

        for (actual, expected) in dequantized
            .as_slice()
            .iter()
            .zip(original.as_slice().iter())
        {
            let error = *actual - *expected;
            squared_error += error * error;
            max_abs_error = max_abs_error.max(error.abs());
        }

        Ok(QuantizationReport {
            elements: self.values.len(),
            f32_bytes: self.f32_bytes(),
            q8_bytes: self.q8_bytes(),
            compression_ratio: self.compression_ratio(),
            mean_squared_error: squared_error / self.values.len() as f32,
            max_abs_error,
        })
    }

    pub fn matmul_f32_rhs(&self, rhs: &Tensor) -> QuantResult<Tensor> {
        self.matmul_f32_rhs_with_threads(rhs, ThreadPoolConfig::new(1))
    }

    pub fn matmul_f32_rhs_parallel(
        &self,
        rhs: &Tensor,
        thread_count: usize,
    ) -> QuantResult<Tensor> {
        self.matmul_f32_rhs_with_threads(rhs, ThreadPoolConfig::new(thread_count))
    }

    pub fn matmul_f32_rhs_with_threads(
        &self,
        rhs: &Tensor,
        config: ThreadPoolConfig,
    ) -> QuantResult<Tensor> {
        ensure_rank(self.shape.dims(), 2)?;
        ensure_rank(rhs.shape().dims(), 2)?;

        let rows = self.shape.dims()[0];
        let inner = self.shape.dims()[1];
        let rhs_inner = rhs.shape().dims()[0];
        let cols = rhs.shape().dims()[1];

        if inner != rhs_inner {
            return Err(QuantError::ShapeMismatch {
                left: self.shape.dims().to_vec(),
                right: rhs.shape().dims().to_vec(),
            });
        }

        let mut out = Tensor::zeros(Shape::new([rows, cols])?);
        matmul_q8_f32_parallel(
            &self.values,
            &self.scales,
            rhs.as_slice(),
            out.as_mut_slice(),
            MatmulQ8F32Dims {
                rows,
                inner,
                cols,
                block_size: self.block_size,
            },
            config,
        )?;

        Ok(out)
    }
}

fn ensure_same_shape(left: &[usize], right: &[usize]) -> QuantResult<()> {
    if left == right {
        Ok(())
    } else {
        Err(QuantError::ShapeMismatch {
            left: left.to_vec(),
            right: right.to_vec(),
        })
    }
}

fn ensure_rank(shape: &[usize], expected: usize) -> QuantResult<()> {
    if shape.len() == expected {
        Ok(())
    } else {
        Err(QuantError::RankMismatch {
            expected,
            actual: shape.len(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32) {
        assert_eq!(actual.len(), expected.len());
        for (left, right) in actual.iter().zip(expected.iter()) {
            assert!(
                (*left - *right).abs() <= tolerance,
                "actual={actual:?}, expected={expected:?}, tolerance={tolerance}"
            );
        }
    }

    #[test]
    fn quantize_and_dequantize_q8_by_blocks() {
        let tensor = Tensor::from_vec(
            Shape::new([8]).unwrap(),
            vec![-1.0, -0.5, 0.0, 0.5, 1.0, 2.0, -2.0, 0.25],
        )
        .unwrap();

        let q8 = Q8Tensor::quantize(&tensor, 4).unwrap();
        let dequantized = q8.dequantize().unwrap();

        assert_eq!(q8.values().len(), 8);
        assert_eq!(q8.scales().len(), 2);
        assert_close(dequantized.as_slice(), tensor.as_slice(), 2.0 / 127.0);
    }

    #[test]
    fn zero_blocks_use_unit_scale() {
        let tensor = Tensor::from_vec(Shape::new([4]).unwrap(), vec![0.0; 4]).unwrap();

        let q8 = Q8Tensor::quantize(&tensor, 4).unwrap();

        assert_eq!(q8.values(), &[0, 0, 0, 0]);
        assert_eq!(q8.scales(), &[1.0]);
        assert_eq!(q8.dequantize().unwrap().as_slice(), &[0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn quality_report_measures_error_and_compression() {
        let tensor = Tensor::from_vec(
            Shape::new([64]).unwrap(),
            (0..64).map(|value| value as f32 / 10.0 - 3.0).collect(),
        )
        .unwrap();
        let q8 = Q8Tensor::quantize(&tensor, DEFAULT_Q8_BLOCK_SIZE).unwrap();

        let report = q8.quality_report(&tensor).unwrap();

        assert_eq!(report.elements, 64);
        assert_eq!(report.f32_bytes, 256);
        assert_eq!(report.q8_bytes, 72);
        assert!(report.compression_ratio > 3.5);
        assert!(report.max_abs_error < 0.03);
    }

    #[test]
    fn matmul_q8_f32_rhs_can_use_exact_parts() {
        let q8 = Q8Tensor::from_parts(
            Shape::new([2, 3]).unwrap(),
            6,
            vec![1, 2, 3, 4, 5, 6],
            vec![1.0],
        )
        .unwrap();
        let rhs = Tensor::from_vec(
            Shape::new([3, 2]).unwrap(),
            vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
        )
        .unwrap();

        let out = q8.matmul_f32_rhs(&rhs).unwrap();

        assert_eq!(out.shape().dims(), &[2, 2]);
        assert_close(out.as_slice(), &[58.0, 64.0, 139.0, 154.0], 1.0e-6);
    }

    #[test]
    fn from_parts_accepts_signed_external_scales() {
        let q8 =
            Q8Tensor::from_parts(Shape::new([3]).unwrap(), 3, vec![1, -2, 3], vec![-0.5]).unwrap();

        let dequantized = q8.dequantize().unwrap();

        assert_close(dequantized.as_slice(), &[-0.5, 1.0, -1.5], 1.0e-6);
    }

    #[test]
    fn matmul_q8_parallel_matches_scalar() {
        let tensor = Tensor::from_vec(
            Shape::new([9, 5]).unwrap(),
            (0..45).map(|index| index as f32 * 0.05 - 1.0).collect(),
        )
        .unwrap();
        let q8 = Q8Tensor::quantize(&tensor, 8).unwrap();
        let rhs = Tensor::from_vec(
            Shape::new([5, 3]).unwrap(),
            (0..15).map(|index| index as f32 * -0.08 + 0.3).collect(),
        )
        .unwrap();

        let scalar = q8.matmul_f32_rhs(&rhs).unwrap();
        let parallel = q8.matmul_f32_rhs_parallel(&rhs, 4).unwrap();

        assert_close(parallel.as_slice(), scalar.as_slice(), 1.0e-6);
    }

    #[test]
    fn from_parts_rejects_bad_scale_count() {
        let err = Q8Tensor::from_parts(Shape::new([5]).unwrap(), 4, vec![1, 2, 3, 4, 5], vec![1.0])
            .unwrap_err();

        assert!(err.to_string().contains("scale length"));
    }

    #[test]
    fn quantize_rejects_non_finite_input() {
        let tensor = Tensor::from_vec(Shape::new([2]).unwrap(), vec![1.0, f32::NAN]).unwrap();

        let err = Q8Tensor::quantize(&tensor, 2).unwrap_err();

        assert!(err.to_string().contains("not finite"));
    }
}
