use crate::{QuantError, QuantResult};
use ferrum_kernels_cpu::{
    matmul_q6_k_f32_parallel, unpack_q6_k_value, MatmulQ6KF32Dims, ThreadPoolConfig,
    Q6_K_BLOCK_BYTES, Q6_K_BLOCK_SIZE,
};
use ferrum_tensor::{Shape, Tensor};
use std::mem::size_of;

#[derive(Debug, Clone, PartialEq)]
pub struct Q6KTensor {
    shape: Shape,
    blocks: Vec<u8>,
}

impl Q6KTensor {
    pub fn from_gguf_blocks(shape: Shape, blocks: Vec<u8>) -> QuantResult<Self> {
        let expected_blocks = shape.num_elements().div_ceil(Q6_K_BLOCK_SIZE);
        let expected_len = expected_blocks.checked_mul(Q6_K_BLOCK_BYTES).ok_or(
            QuantError::InvalidPackedLength {
                expected: usize::MAX,
                actual: blocks.len(),
            },
        )?;
        if blocks.len() != expected_len {
            return Err(QuantError::InvalidPackedLength {
                expected: expected_len,
                actual: blocks.len(),
            });
        }

        Ok(Self { shape, blocks })
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    pub fn blocks(&self) -> &[u8] {
        &self.blocks
    }

    pub fn q6_k_bytes(&self) -> usize {
        self.blocks.len() * size_of::<u8>()
    }

    pub fn f32_bytes(&self) -> usize {
        self.shape.num_elements() * size_of::<f32>()
    }

    pub fn compression_ratio(&self) -> f32 {
        self.f32_bytes() as f32 / self.q6_k_bytes() as f32
    }

    pub fn dequantize(&self) -> QuantResult<Tensor> {
        let data = (0..self.shape.num_elements())
            .map(|index| unpack_q6_k_value(&self.blocks, index))
            .collect::<Vec<_>>();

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
            .map(|index| unpack_q6_k_value(&self.blocks, index))
            .collect())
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
        matmul_q6_k_f32_parallel(
            &self.blocks,
            rhs.as_slice(),
            out.as_mut_slice(),
            MatmulQ6KF32Dims { rows, inner, cols },
            config,
        )?;

        Ok(out)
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
    use ferrum_kernels_cpu::{matmul_f32, Q6_K_BLOCK_BYTES};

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
    fn from_gguf_blocks_validates_length() {
        let error =
            Q6KTensor::from_gguf_blocks(Shape::new([257]).unwrap(), vec![0; Q6_K_BLOCK_BYTES])
                .unwrap_err();

        assert!(error.to_string().contains("packed value length"));
    }

    #[test]
    fn dequantize_expands_q6_k_blocks() {
        let mut quantized = [0i8; 256];
        quantized[0] = -32;
        quantized[1] = -1;
        quantized[2] = 0;
        quantized[3] = 31;
        quantized[16] = 3;
        let mut scales = [1i8; 16];
        scales[1] = -2;
        let blocks = q6_k_fixture_block(&quantized, &scales, f32_to_fixture_f16(0.5));

        let tensor = Q6KTensor::from_gguf_blocks(Shape::new([20]).unwrap(), blocks).unwrap();
        let dequantized = tensor.dequantize().unwrap();

        assert_eq!(dequantized.as_slice()[0], -16.0);
        assert_eq!(dequantized.as_slice()[1], -0.5);
        assert_eq!(dequantized.as_slice()[2], 0.0);
        assert_eq!(dequantized.as_slice()[3], 15.5);
        assert_eq!(dequantized.as_slice()[16], -3.0);
    }

    #[test]
    fn matmul_q6_k_f32_rhs_matches_dequantized_f32() {
        let rows = 2;
        let inner = 256;
        let cols = 3;
        let mut blocks = Vec::new();
        for block_index in 0..2 {
            let mut quantized = [0i8; 256];
            for (index, value) in quantized.iter_mut().enumerate() {
                *value = ((index * 5 + block_index * 11) % 64) as i8 - 32;
            }
            let mut scales = [1i8; 16];
            for (index, scale) in scales.iter_mut().enumerate() {
                let value = ((index + block_index) % 5) as i8 - 2;
                *scale = if value == 0 { 3 } else { value };
            }
            blocks.extend(q6_k_fixture_block(
                &quantized,
                &scales,
                f32_to_fixture_f16(0.5),
            ));
        }
        let q6 = Q6KTensor::from_gguf_blocks(Shape::new([rows, inner]).unwrap(), blocks).unwrap();
        let rhs = Tensor::from_vec(
            Shape::new([inner, cols]).unwrap(),
            (0..inner * cols)
                .map(|index| (index % 17) as f32 * 0.03 - 0.2)
                .collect(),
        )
        .unwrap();
        let f32_lhs = q6.dequantize().unwrap();
        let mut expected = vec![0.0; rows * cols];
        matmul_f32(
            f32_lhs.as_slice(),
            rhs.as_slice(),
            &mut expected,
            rows,
            inner,
            cols,
        )
        .unwrap();

        let actual = q6.matmul_f32_rhs(&rhs).unwrap();
        let parallel = q6.matmul_f32_rhs_parallel(&rhs, 4).unwrap();

        assert_close(actual.as_slice(), &expected, 1.0e-4);
        assert_close(parallel.as_slice(), actual.as_slice(), 1.0e-4);
    }

    fn q6_k_fixture_block(quantized: &[i8; 256], scales: &[i8; 16], delta: u16) -> Vec<u8> {
        let mut ql = [0u8; 128];
        let mut qh = [0u8; 64];
        for (local_index, value) in quantized.iter().enumerate() {
            let encoded = (i16::from(*value) + 32).clamp(0, 63) as u8;
            set_q6_k_low_nibble(&mut ql, local_index, encoded & 0x0f);
            set_q6_k_high_bits(&mut qh, local_index, encoded >> 4);
        }

        let mut bytes = Vec::with_capacity(Q6_K_BLOCK_BYTES);
        bytes.extend_from_slice(&ql);
        bytes.extend_from_slice(&qh);
        bytes.extend(scales.iter().map(|scale| *scale as u8));
        bytes.extend_from_slice(&delta.to_le_bytes());
        bytes
    }

    fn set_q6_k_low_nibble(ql: &mut [u8; 128], local_index: usize, nibble: u8) {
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
            ql[byte_index] = (ql[byte_index] & 0xf0) | nibble;
        } else {
            ql[byte_index] = (ql[byte_index] & 0x0f) | (nibble << 4);
        }
    }

    fn set_q6_k_high_bits(qh: &mut [u8; 64], local_index: usize, high_bits: u8) {
        let group = local_index / 32;
        let offset = local_index % 32;
        let byte_index = if group < 4 { offset } else { 32 + offset };
        let shift = (group % 4) * 2;
        qh[byte_index] |= high_bits << shift;
    }

    fn f32_to_fixture_f16(value: f32) -> u16 {
        match value {
            0.0 => 0x0000,
            0.5 => 0x3800,
            1.0 => 0x3c00,
            -2.0 => 0xc000,
            _ => unreachable!("fixture only encodes simple f16 values"),
        }
    }
}
