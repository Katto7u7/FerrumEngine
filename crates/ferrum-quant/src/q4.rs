use crate::{QuantError, QuantResult};
use ferrum_kernels_cpu::{matmul_q4_f32_parallel, MatmulQ4F32Dims, ThreadPoolConfig};
use ferrum_tensor::{Shape, Tensor};
use std::mem::size_of;

pub const DEFAULT_Q4_BLOCK_SIZE: usize = 32;

#[derive(Debug, Clone, PartialEq)]
pub struct Q4Tensor {
    shape: Shape,
    block_size: usize,
    packed_values: Vec<u8>,
    scales: Vec<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Q4QuantizationReport {
    pub elements: usize,
    pub f32_bytes: usize,
    pub q4_bytes: usize,
    pub compression_ratio: f32,
    pub mean_squared_error: f32,
    pub max_abs_error: f32,
}

impl Q4Tensor {
    pub fn quantize(tensor: &Tensor, block_size: usize) -> QuantResult<Self> {
        if block_size == 0 {
            return Err(QuantError::InvalidBlockSize);
        }

        let mut unpacked_values = Vec::with_capacity(tensor.as_slice().len());
        let mut scales = Vec::with_capacity(tensor.as_slice().len().div_ceil(block_size));

        for (chunk_index, chunk) in tensor.as_slice().chunks(block_size).enumerate() {
            let mut max_abs = 0.0_f32;
            for (index_in_chunk, value) in chunk.iter().copied().enumerate() {
                if !value.is_finite() {
                    return Err(QuantError::NonFiniteInput {
                        index: chunk_index * block_size + index_in_chunk,
                        value,
                    });
                }
                max_abs = max_abs.max(value.abs());
            }

            let scale = if max_abs == 0.0 { 1.0 } else { max_abs / 7.0 };
            scales.push(scale);

            for value in chunk {
                let quantized = (*value / scale).round().clamp(-7.0, 7.0) as i8;
                unpacked_values.push(quantized);
            }
        }

        let packed_values = pack_q4_values(&unpacked_values);
        Self::from_parts(tensor.shape().clone(), block_size, packed_values, scales)
    }

    pub fn from_parts(
        shape: Shape,
        block_size: usize,
        packed_values: Vec<u8>,
        scales: Vec<f32>,
    ) -> QuantResult<Self> {
        if block_size == 0 {
            return Err(QuantError::InvalidBlockSize);
        }

        let element_count = shape.num_elements();
        let expected_packed_len = element_count.div_ceil(2);
        if packed_values.len() != expected_packed_len {
            return Err(QuantError::InvalidPackedLength {
                expected: expected_packed_len,
                actual: packed_values.len(),
            });
        }

        let expected_scales = element_count.div_ceil(block_size);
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
            packed_values,
            scales,
        })
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    pub fn packed_values(&self) -> &[u8] {
        &self.packed_values
    }

    pub fn scales(&self) -> &[f32] {
        &self.scales
    }

    pub fn q4_bytes(&self) -> usize {
        self.packed_values.len() * size_of::<u8>() + self.scales.len() * size_of::<f32>()
    }

    pub fn f32_bytes(&self) -> usize {
        self.shape.num_elements() * size_of::<f32>()
    }

    pub fn compression_ratio(&self) -> f32 {
        self.f32_bytes() as f32 / self.q4_bytes() as f32
    }

    pub fn dequantize(&self) -> QuantResult<Tensor> {
        let mut data = Vec::with_capacity(self.shape.num_elements());

        for index in 0..self.shape.num_elements() {
            let block = index / self.block_size;
            let value = unpack_q4_value(&self.packed_values, index) as f32 * self.scales[block];
            data.push(value);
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
            .map(|index| {
                let block = index / self.block_size;
                unpack_q4_value(&self.packed_values, index) as f32 * self.scales[block]
            })
            .collect())
    }

    pub fn quality_report(&self, original: &Tensor) -> QuantResult<Q4QuantizationReport> {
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

        Ok(Q4QuantizationReport {
            elements: self.shape.num_elements(),
            f32_bytes: self.f32_bytes(),
            q4_bytes: self.q4_bytes(),
            compression_ratio: self.compression_ratio(),
            mean_squared_error: squared_error / self.shape.num_elements() as f32,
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
        matmul_q4_f32_parallel(
            &self.packed_values,
            &self.scales,
            rhs.as_slice(),
            out.as_mut_slice(),
            MatmulQ4F32Dims {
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

fn pack_q4_values(values: &[i8]) -> Vec<u8> {
    values
        .chunks(2)
        .map(|chunk| {
            let first = encode_q4_nibble(chunk[0]);
            let second = chunk.get(1).copied().map(encode_q4_nibble).unwrap_or(0);
            first | (second << 4)
        })
        .collect()
}

fn encode_q4_nibble(value: i8) -> u8 {
    (value & 0x0f) as u8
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
    fn quantize_and_dequantize_q4_by_blocks() {
        let tensor = Tensor::from_vec(
            Shape::new([8]).unwrap(),
            vec![-1.0, -0.5, 0.0, 0.5, 1.0, 2.0, -2.0, 0.25],
        )
        .unwrap();

        let q4 = Q4Tensor::quantize(&tensor, 4).unwrap();
        let dequantized = q4.dequantize().unwrap();

        assert_eq!(q4.packed_values().len(), 4);
        assert_eq!(q4.scales().len(), 2);
        assert_close(dequantized.as_slice(), tensor.as_slice(), 2.0 / 7.0);
    }

    #[test]
    fn zero_blocks_use_unit_scale() {
        let tensor = Tensor::from_vec(Shape::new([5]).unwrap(), vec![0.0; 5]).unwrap();

        let q4 = Q4Tensor::quantize(&tensor, 4).unwrap();

        assert_eq!(q4.packed_values(), &[0, 0, 0]);
        assert_eq!(q4.scales(), &[1.0, 1.0]);
        assert_eq!(
            q4.dequantize().unwrap().as_slice(),
            &[0.0, 0.0, 0.0, 0.0, 0.0]
        );
    }

    #[test]
    fn quality_report_measures_error_and_compression() {
        let tensor = Tensor::from_vec(
            Shape::new([64]).unwrap(),
            (0..64).map(|value| value as f32 / 10.0 - 3.0).collect(),
        )
        .unwrap();
        let q4 = Q4Tensor::quantize(&tensor, DEFAULT_Q4_BLOCK_SIZE).unwrap();

        let report = q4.quality_report(&tensor).unwrap();

        assert_eq!(report.elements, 64);
        assert_eq!(report.f32_bytes, 256);
        assert_eq!(report.q4_bytes, 40);
        assert!(report.compression_ratio > 6.0);
        assert!(report.max_abs_error < 0.25);
    }

    #[test]
    fn matmul_q4_f32_rhs_can_use_exact_parts() {
        let q4 = Q4Tensor::from_parts(
            Shape::new([2, 3]).unwrap(),
            6,
            vec![pack_pair(1, 2), pack_pair(3, 4), pack_pair(5, 6)],
            vec![1.0],
        )
        .unwrap();
        let rhs = Tensor::from_vec(
            Shape::new([3, 2]).unwrap(),
            vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
        )
        .unwrap();

        let out = q4.matmul_f32_rhs(&rhs).unwrap();

        assert_eq!(out.shape().dims(), &[2, 2]);
        assert_close(out.as_slice(), &[58.0, 64.0, 139.0, 154.0], 1.0e-6);
    }

    #[test]
    fn from_parts_accepts_signed_external_scales() {
        let q4 = Q4Tensor::from_parts(
            Shape::new([4]).unwrap(),
            4,
            vec![pack_pair(1, -2), pack_pair(3, -4)],
            vec![-0.5],
        )
        .unwrap();

        let dequantized = q4.dequantize().unwrap();

        assert_close(dequantized.as_slice(), &[-0.5, 1.0, -1.5, 2.0], 1.0e-6);
    }

    #[test]
    fn matmul_q4_parallel_matches_scalar() {
        let tensor = Tensor::from_vec(
            Shape::new([8, 5]).unwrap(),
            (0..40).map(|index| index as f32 * 0.06 - 1.0).collect(),
        )
        .unwrap();
        let q4 = Q4Tensor::quantize(&tensor, 8).unwrap();
        let rhs = Tensor::from_vec(
            Shape::new([5, 3]).unwrap(),
            (0..15).map(|index| index as f32 * -0.07 + 0.2).collect(),
        )
        .unwrap();

        let scalar = q4.matmul_f32_rhs(&rhs).unwrap();
        let parallel = q4.matmul_f32_rhs_parallel(&rhs, 4).unwrap();

        assert_close(parallel.as_slice(), scalar.as_slice(), 1.0e-6);
    }

    #[test]
    fn q4_pack_round_trips_signed_nibbles() {
        let packed = pack_q4_values(&[-7, -1, 0, 7]);

        assert_eq!(packed.len(), 2);
        assert_eq!(unpack_q4_value(&packed, 0), -7);
        assert_eq!(unpack_q4_value(&packed, 1), -1);
        assert_eq!(unpack_q4_value(&packed, 2), 0);
        assert_eq!(unpack_q4_value(&packed, 3), 7);
    }

    #[test]
    fn from_parts_rejects_bad_packed_length() {
        let err = Q4Tensor::from_parts(Shape::new([5]).unwrap(), 4, vec![0, 0], vec![1.0, 1.0])
            .unwrap_err();

        assert!(err.to_string().contains("packed value length"));
    }

    #[test]
    fn quantize_rejects_non_finite_input() {
        let tensor = Tensor::from_vec(Shape::new([2]).unwrap(), vec![1.0, f32::INFINITY]).unwrap();

        let err = Q4Tensor::quantize(&tensor, 2).unwrap_err();

        assert!(err.to_string().contains("not finite"));
    }

    fn pack_pair(first: i8, second: i8) -> u8 {
        encode_q4_nibble(first) | (encode_q4_nibble(second) << 4)
    }
}
