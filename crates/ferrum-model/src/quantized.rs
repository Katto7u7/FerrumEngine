use crate::{ModelError, ModelResult};
use ferrum_kernels_cpu::{
    matmul_gguf_q4_0_f32_parallel, matmul_gguf_q8_0_f32_parallel, matmul_q6_k_f32_parallel,
    unpack_q6_k_value, MatmulGgufF32Dims, MatmulQ6KF32Dims, ThreadPoolConfig,
    GGUF_Q4_0_BLOCK_BYTES, GGUF_Q4_0_BLOCK_SIZE, GGUF_Q8_0_BLOCK_BYTES, GGUF_Q8_0_BLOCK_SIZE,
    Q6_K_BLOCK_BYTES, Q6_K_BLOCK_SIZE,
};
use ferrum_quant::{Q4Tensor, Q6KTensor, Q8Tensor, DEFAULT_Q4_BLOCK_SIZE, DEFAULT_Q8_BLOCK_SIZE};
use ferrum_tensor::{Shape, Tensor};
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    mem::size_of_val,
    sync::{Arc, Mutex},
};

const FILE_BACKED_LINEAR_WINDOW_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug, Clone)]
pub enum QuantizedLinearWeight {
    Q8(Q8Tensor),
    Q4(Q4Tensor),
    Q6K(Q6KTensor),
    FileBackedGguf(FileBackedGgufLinear),
}

#[derive(Debug, Clone)]
pub enum QuantizedEmbeddingWeight {
    F32(Tensor),
    Q8(Q8Tensor),
    Q4(Q4Tensor),
    Q6K(Q6KTensor),
    FileBackedGguf(FileBackedGgufEmbedding),
}

#[derive(Debug, Clone)]
pub struct FileBackedGgufEmbedding {
    file: Arc<Mutex<File>>,
    shape: Shape,
    format: FileBackedGgufTensorFormat,
    absolute_offset: u64,
    byte_len: u64,
}

#[derive(Debug, Clone)]
pub struct FileBackedGgufLinear {
    file: Arc<Mutex<File>>,
    transposed_shape: Shape,
    format: FileBackedGgufTensorFormat,
    absolute_offset: u64,
    byte_len: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FileBackedGgufTensorFormat {
    Q4_0,
    Q8_0,
    Q6K,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightQuantization {
    Q8,
    Q4,
}

impl QuantizedLinearWeight {
    pub fn quantize_rhs(
        weight: &Tensor,
        quantization: WeightQuantization,
        block_size: usize,
    ) -> ModelResult<Self> {
        let transposed = transpose_2d(weight)?;
        Ok(match quantization {
            WeightQuantization::Q8 => Self::Q8(Q8Tensor::quantize(&transposed, block_size)?),
            WeightQuantization::Q4 => Self::Q4(Q4Tensor::quantize(&transposed, block_size)?),
        })
    }

    pub fn matmul_f32_lhs(&self, lhs: &Tensor) -> ModelResult<Tensor> {
        self.matmul_f32_lhs_with_threads(lhs, ThreadPoolConfig::new(1))
    }

    pub fn matmul_f32_lhs_with_threads(
        &self,
        lhs: &Tensor,
        config: ThreadPoolConfig,
    ) -> ModelResult<Tensor> {
        let lhs_transposed = transpose_2d(lhs)?;
        let out_transposed = match self {
            Self::Q8(weight) => weight.matmul_f32_rhs_with_threads(&lhs_transposed, config)?,
            Self::Q4(weight) => weight.matmul_f32_rhs_with_threads(&lhs_transposed, config)?,
            Self::Q6K(weight) => weight.matmul_f32_rhs_with_threads(&lhs_transposed, config)?,
            Self::FileBackedGguf(weight) => {
                weight.matmul_f32_rhs_with_threads(&lhs_transposed, config)?
            }
        };
        transpose_2d(&out_transposed)
    }

    pub fn transposed_shape(&self) -> &[usize] {
        match self {
            Self::Q8(weight) => weight.shape().dims(),
            Self::Q4(weight) => weight.shape().dims(),
            Self::Q6K(weight) => weight.shape().dims(),
            Self::FileBackedGguf(weight) => weight.transposed_shape.dims(),
        }
    }

    pub fn resident_bytes(&self) -> usize {
        match self {
            Self::Q8(weight) => weight.q8_bytes(),
            Self::Q4(weight) => weight.q4_bytes(),
            Self::Q6K(weight) => weight.q6_k_bytes(),
            Self::FileBackedGguf(_) => 0,
        }
    }

    pub(crate) fn from_transposed_q8(weight: Q8Tensor) -> Self {
        Self::Q8(weight)
    }

    pub(crate) fn from_transposed_q4(weight: Q4Tensor) -> Self {
        Self::Q4(weight)
    }

    pub(crate) fn from_transposed_q6_k(weight: Q6KTensor) -> Self {
        Self::Q6K(weight)
    }

    pub(crate) fn from_file_backed_gguf(
        file: File,
        transposed_shape: Shape,
        format: FileBackedGgufTensorFormat,
        absolute_offset: u64,
        byte_len: u64,
    ) -> ModelResult<Self> {
        if transposed_shape.dims().len() != 2 {
            return Err(ModelError::Format(format!(
                "file-backed GGUF linear requires rank 2 shape, got {:?}",
                transposed_shape.dims()
            )));
        }

        Ok(Self::FileBackedGguf(FileBackedGgufLinear {
            file: Arc::new(Mutex::new(file)),
            transposed_shape,
            format,
            absolute_offset,
            byte_len,
        }))
    }
}

impl QuantizedEmbeddingWeight {
    pub fn from_f32(weight: Tensor) -> Self {
        Self::F32(weight)
    }

    pub(crate) fn from_q8(weight: Q8Tensor) -> Self {
        Self::Q8(weight)
    }

    pub(crate) fn from_q4(weight: Q4Tensor) -> Self {
        Self::Q4(weight)
    }

    pub(crate) fn from_q6_k(weight: Q6KTensor) -> Self {
        Self::Q6K(weight)
    }

    pub(crate) fn from_file_backed_gguf(
        file: File,
        shape: Shape,
        format: FileBackedGgufTensorFormat,
        absolute_offset: u64,
        byte_len: u64,
    ) -> ModelResult<Self> {
        if shape.dims().len() != 2 {
            return Err(ModelError::Format(format!(
                "file-backed GGUF embedding requires rank 2 shape, got {:?}",
                shape.dims()
            )));
        }

        Ok(Self::FileBackedGguf(FileBackedGgufEmbedding {
            file: Arc::new(Mutex::new(file)),
            shape,
            format,
            absolute_offset,
            byte_len,
        }))
    }

    pub fn shape(&self) -> &[usize] {
        match self {
            Self::F32(weight) => weight.shape().dims(),
            Self::Q8(weight) => weight.shape().dims(),
            Self::Q4(weight) => weight.shape().dims(),
            Self::Q6K(weight) => weight.shape().dims(),
            Self::FileBackedGguf(weight) => weight.shape.dims(),
        }
    }

    pub fn resident_bytes(&self) -> usize {
        match self {
            Self::F32(weight) => size_of_val(weight.as_slice()),
            Self::Q8(weight) => weight.q8_bytes(),
            Self::Q4(weight) => weight.q4_bytes(),
            Self::Q6K(weight) => weight.q6_k_bytes(),
            Self::FileBackedGguf(_) => 0,
        }
    }

    pub(crate) fn embed_tokens(&self, token_ids: &[usize]) -> ModelResult<Tensor> {
        let dims = self.shape();
        if dims.len() != 2 {
            return Err(ModelError::Format(format!(
                "token embedding must be rank 2, got shape {dims:?}"
            )));
        }

        let hidden_size = dims[1];
        let mut data = Vec::with_capacity(token_ids.len() * hidden_size);
        for token_id in token_ids {
            data.extend(self.row(*token_id)?);
        }

        Ok(Tensor::from_vec(
            Shape::new([token_ids.len(), hidden_size])?,
            data,
        )?)
    }

    pub(crate) fn to_tensor(&self) -> ModelResult<Tensor> {
        Ok(match self {
            Self::F32(weight) => weight.clone(),
            Self::Q8(weight) => weight.dequantize()?,
            Self::Q4(weight) => weight.dequantize()?,
            Self::Q6K(weight) => weight.dequantize()?,
            Self::FileBackedGguf(weight) => weight.dequantize()?,
        })
    }

    fn row(&self, row: usize) -> ModelResult<Vec<f32>> {
        Ok(match self {
            Self::F32(weight) => {
                let dims = weight.shape().dims();
                let cols = dims[1];
                let start = row * cols;
                weight.as_slice()[start..start + cols].to_vec()
            }
            Self::Q8(weight) => weight.dequantize_row(row)?,
            Self::Q4(weight) => weight.dequantize_row(row)?,
            Self::Q6K(weight) => weight.dequantize_row(row)?,
            Self::FileBackedGguf(weight) => weight.dequantize_row(row)?,
        })
    }
}

impl FileBackedGgufEmbedding {
    fn dequantize(&self) -> ModelResult<Tensor> {
        let rows = self.shape.dims()[0];
        let cols = self.shape.dims()[1];
        let mut data = Vec::with_capacity(rows * cols);
        for row in 0..rows {
            data.extend(self.dequantize_row(row)?);
        }

        Ok(Tensor::from_vec(self.shape.clone(), data)?)
    }

    fn dequantize_row(&self, row: usize) -> ModelResult<Vec<f32>> {
        let rows = self.shape.dims()[0];
        if row >= rows {
            return Err(ModelError::Format(format!(
                "embedding row {row} is outside row count {rows}"
            )));
        }

        match self.format {
            FileBackedGgufTensorFormat::Q4_0 => {
                self.dequantize_blocked_row(row, 32, 18, decode_gguf_q4_0_blocks)
            }
            FileBackedGgufTensorFormat::Q8_0 => {
                self.dequantize_blocked_row(row, 32, 34, decode_gguf_q8_0_blocks)
            }
            FileBackedGgufTensorFormat::Q6K => self.dequantize_blocked_row(
                row,
                Q6_K_BLOCK_SIZE,
                Q6_K_BLOCK_BYTES,
                decode_gguf_q6_k_blocks,
            ),
        }
    }

    fn dequantize_blocked_row(
        &self,
        row: usize,
        block_size: usize,
        block_bytes: usize,
        decode_blocks: fn(&[u8], usize, usize) -> Vec<f32>,
    ) -> ModelResult<Vec<f32>> {
        let cols = self.shape.dims()[1];
        let start_element = row
            .checked_mul(cols)
            .ok_or_else(|| ModelError::Format("embedding row offset overflow".to_owned()))?;
        let end_element = start_element
            .checked_add(cols)
            .ok_or_else(|| ModelError::Format("embedding row range overflow".to_owned()))?;
        let start_block = start_element / block_size;
        let end_block = end_element.div_ceil(block_size);
        let block_offset = start_element - start_block * block_size;
        let block_count = end_block - start_block;
        let read_len = block_count
            .checked_mul(block_bytes)
            .ok_or_else(|| ModelError::Format("embedding row byte length overflow".to_owned()))?;
        let relative_offset = start_block
            .checked_mul(block_bytes)
            .ok_or_else(|| ModelError::Format("embedding row byte offset overflow".to_owned()))?;
        let relative_end = relative_offset
            .checked_add(read_len)
            .ok_or_else(|| ModelError::Format("embedding row byte range overflow".to_owned()))?;
        let byte_len = usize::try_from(self.byte_len)
            .map_err(|_| ModelError::Format("embedding byte length exceeds usize".to_owned()))?;
        if relative_end > byte_len {
            return Err(ModelError::Format(format!(
                "embedding row {row} byte range {relative_offset}..{relative_end} exceeds tensor byte length {byte_len}"
            )));
        }

        let mut bytes = vec![0u8; read_len];
        {
            let mut file = self.file.lock().map_err(|_| {
                ModelError::Format("file-backed embedding lock is poisoned".to_owned())
            })?;
            let absolute_offset = self
                .absolute_offset
                .checked_add(u64::try_from(relative_offset).map_err(|_| {
                    ModelError::Format("embedding row byte offset exceeds u64".to_owned())
                })?)
                .ok_or_else(|| {
                    ModelError::Format("embedding row absolute byte offset overflow".to_owned())
                })?;
            file.seek(SeekFrom::Start(absolute_offset))?;
            file.read_exact(&mut bytes)?;
        }

        Ok(decode_blocks(&bytes, block_offset, cols))
    }
}

impl FileBackedGgufLinear {
    fn matmul_f32_rhs_with_threads(
        &self,
        rhs: &Tensor,
        config: ThreadPoolConfig,
    ) -> ModelResult<Tensor> {
        self.matmul_f32_rhs_with_max_window_bytes(rhs, config, FILE_BACKED_LINEAR_WINDOW_BYTES)
    }

    fn matmul_f32_rhs_with_max_window_bytes(
        &self,
        rhs: &Tensor,
        config: ThreadPoolConfig,
        max_window_bytes: usize,
    ) -> ModelResult<Tensor> {
        let dims = self.matmul_dims(rhs)?;
        let mut out = Tensor::zeros(Shape::new([dims.rows, dims.cols])?);
        let layout = self.format.block_layout();
        if dims.inner.is_multiple_of(layout.block_size) {
            self.matmul_f32_rhs_windowed(rhs, out.as_mut_slice(), dims, config, max_window_bytes)?;
            return Ok(out);
        }

        let bytes = self.read_all_bytes()?;
        self.matmul_f32_rhs_bytes(&bytes, rhs.as_slice(), out.as_mut_slice(), dims, config)?;
        Ok(out)
    }

    fn matmul_f32_rhs_windowed(
        &self,
        rhs: &Tensor,
        out: &mut [f32],
        dims: MatmulGgufF32Dims,
        config: ThreadPoolConfig,
        max_window_bytes: usize,
    ) -> ModelResult<()> {
        let layout = self.format.block_layout();
        let blocks_per_row = dims.inner / layout.block_size;
        let bytes_per_row = blocks_per_row
            .checked_mul(layout.block_bytes)
            .ok_or_else(|| ModelError::Format("file-backed row byte length overflow".to_owned()))?;
        let rows_per_window = (max_window_bytes / bytes_per_row).max(1);

        let mut row_start = 0usize;
        while row_start < dims.rows {
            let row_count = rows_per_window.min(dims.rows - row_start);
            let relative_block_start = row_start.checked_mul(blocks_per_row).ok_or_else(|| {
                ModelError::Format("file-backed block offset overflow".to_owned())
            })?;
            let relative_offset = relative_block_start
                .checked_mul(layout.block_bytes)
                .ok_or_else(|| ModelError::Format("file-backed byte offset overflow".to_owned()))?;
            let read_len = row_count.checked_mul(bytes_per_row).ok_or_else(|| {
                ModelError::Format("file-backed window byte length overflow".to_owned())
            })?;
            let bytes = self.read_byte_range(relative_offset, read_len)?;
            let out_start = row_start.checked_mul(dims.cols).ok_or_else(|| {
                ModelError::Format("file-backed output offset overflow".to_owned())
            })?;
            let out_len = row_count.checked_mul(dims.cols).ok_or_else(|| {
                ModelError::Format("file-backed output length overflow".to_owned())
            })?;
            let out_end = out_start.checked_add(out_len).ok_or_else(|| {
                ModelError::Format("file-backed output range overflow".to_owned())
            })?;
            let window_dims = MatmulGgufF32Dims {
                rows: row_count,
                inner: dims.inner,
                cols: dims.cols,
            };
            self.matmul_f32_rhs_bytes(
                &bytes,
                rhs.as_slice(),
                &mut out[out_start..out_end],
                window_dims,
                config,
            )?;
            row_start += row_count;
        }

        Ok(())
    }

    fn matmul_f32_rhs_bytes(
        &self,
        bytes: &[u8],
        rhs: &[f32],
        out: &mut [f32],
        dims: MatmulGgufF32Dims,
        config: ThreadPoolConfig,
    ) -> ModelResult<()> {
        match self.format {
            FileBackedGgufTensorFormat::Q4_0 => {
                matmul_gguf_q4_0_f32_parallel(bytes, rhs, out, dims, config)?;
            }
            FileBackedGgufTensorFormat::Q8_0 => {
                matmul_gguf_q8_0_f32_parallel(bytes, rhs, out, dims, config)?;
            }
            FileBackedGgufTensorFormat::Q6K => {
                matmul_q6_k_f32_parallel(
                    bytes,
                    rhs,
                    out,
                    MatmulQ6KF32Dims {
                        rows: dims.rows,
                        inner: dims.inner,
                        cols: dims.cols,
                    },
                    config,
                )?;
            }
        }

        Ok(())
    }

    fn matmul_dims(&self, rhs: &Tensor) -> ModelResult<MatmulGgufF32Dims> {
        let lhs_shape = self.transposed_shape.dims();
        let rhs_shape = rhs.shape().dims();
        if lhs_shape.len() != 2 || rhs_shape.len() != 2 {
            return Err(ModelError::Format(format!(
                "file-backed GGUF matmul requires rank 2 tensors, got lhs {lhs_shape:?}, rhs {rhs_shape:?}"
            )));
        }

        let rows = lhs_shape[0];
        let inner = lhs_shape[1];
        let rhs_inner = rhs_shape[0];
        let cols = rhs_shape[1];
        if inner != rhs_inner {
            return Err(ModelError::Format(format!(
                "file-backed GGUF matmul shape mismatch: lhs {lhs_shape:?}, rhs {rhs_shape:?}"
            )));
        }

        Ok(MatmulGgufF32Dims { rows, inner, cols })
    }

    fn read_all_bytes(&self) -> ModelResult<Vec<u8>> {
        let len = usize::try_from(self.byte_len)
            .map_err(|_| ModelError::Format("linear byte length exceeds usize".to_owned()))?;
        self.read_byte_range(0, len)
    }

    fn read_byte_range(&self, relative_offset: usize, len: usize) -> ModelResult<Vec<u8>> {
        let byte_len = usize::try_from(self.byte_len)
            .map_err(|_| ModelError::Format("linear byte length exceeds usize".to_owned()))?;
        let relative_end = relative_offset
            .checked_add(len)
            .ok_or_else(|| ModelError::Format("linear byte range overflow".to_owned()))?;
        if relative_end > byte_len {
            return Err(ModelError::Format(format!(
                "linear byte range {relative_offset}..{relative_end} exceeds tensor byte length {byte_len}"
            )));
        }

        let mut bytes = vec![0u8; len];
        let mut file = self
            .file
            .lock()
            .map_err(|_| ModelError::Format("file-backed linear lock is poisoned".to_owned()))?;
        let absolute_offset = self
            .absolute_offset
            .checked_add(
                u64::try_from(relative_offset)
                    .map_err(|_| ModelError::Format("linear byte offset exceeds u64".to_owned()))?,
            )
            .ok_or_else(|| ModelError::Format("linear absolute byte offset overflow".to_owned()))?;
        file.seek(SeekFrom::Start(absolute_offset))?;
        file.read_exact(&mut bytes)?;
        Ok(bytes)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct GgufBlockLayout {
    block_size: usize,
    block_bytes: usize,
}

impl FileBackedGgufTensorFormat {
    fn block_layout(self) -> GgufBlockLayout {
        match self {
            Self::Q4_0 => GgufBlockLayout {
                block_size: GGUF_Q4_0_BLOCK_SIZE,
                block_bytes: GGUF_Q4_0_BLOCK_BYTES,
            },
            Self::Q8_0 => GgufBlockLayout {
                block_size: GGUF_Q8_0_BLOCK_SIZE,
                block_bytes: GGUF_Q8_0_BLOCK_BYTES,
            },
            Self::Q6K => GgufBlockLayout {
                block_size: Q6_K_BLOCK_SIZE,
                block_bytes: Q6_K_BLOCK_BYTES,
            },
        }
    }
}

fn decode_gguf_q4_0_blocks(bytes: &[u8], block_offset: usize, len: usize) -> Vec<f32> {
    const BLOCK_SIZE: usize = 32;
    const BLOCK_BYTES: usize = 18;

    let mut values = Vec::with_capacity(bytes.len() / BLOCK_BYTES * BLOCK_SIZE);
    for block in bytes.chunks_exact(BLOCK_BYTES) {
        let delta = f16_to_f32(u16::from_le_bytes(
            block[0..2].try_into().expect("slice length is 2"),
        ));
        for packed in &block[2..18] {
            for nibble in [packed & 0x0f, packed >> 4] {
                values.push((i32::from(nibble) - 8) as f32 * delta);
            }
        }
    }

    values[block_offset..block_offset + len].to_vec()
}

fn decode_gguf_q8_0_blocks(bytes: &[u8], block_offset: usize, len: usize) -> Vec<f32> {
    const BLOCK_SIZE: usize = 32;
    const BLOCK_BYTES: usize = 34;

    let mut values = Vec::with_capacity(bytes.len() / BLOCK_BYTES * BLOCK_SIZE);
    for block in bytes.chunks_exact(BLOCK_BYTES) {
        let delta = f16_to_f32(u16::from_le_bytes(
            block[0..2].try_into().expect("slice length is 2"),
        ));
        values.extend(
            block[2..34]
                .iter()
                .map(|value| i8::from_le_bytes([*value]) as f32 * delta),
        );
    }

    values[block_offset..block_offset + len].to_vec()
}

fn decode_gguf_q6_k_blocks(bytes: &[u8], block_offset: usize, len: usize) -> Vec<f32> {
    (block_offset..block_offset + len)
        .map(|index| unpack_q6_k_value(bytes, index))
        .collect()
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
            let exponent_bits = ((exponent as u32) + 112) << 23;
            sign | exponent_bits | ((fraction as u32) << 13)
        }
    };

    f32::from_bits(f32_bits)
}

impl WeightQuantization {
    pub fn default_block_size(self) -> usize {
        match self {
            Self::Q8 => DEFAULT_Q8_BLOCK_SIZE,
            Self::Q4 => DEFAULT_Q4_BLOCK_SIZE,
        }
    }
}

pub(crate) fn ensure_quantized_embedding_shape(
    weight: &QuantizedEmbeddingWeight,
    expected: &[usize],
    name: &str,
) -> ModelResult<()> {
    let actual = weight.shape();
    if actual == expected {
        Ok(())
    } else {
        Err(ModelError::Format(format!(
            "embedding tensor {name} shape mismatch: expected {expected:?}, got {actual:?}"
        )))
    }
}

pub(crate) fn ensure_quantized_linear_shape(
    weight: &QuantizedLinearWeight,
    expected: &[usize],
    name: &str,
) -> ModelResult<()> {
    let transposed = weight.transposed_shape();
    if expected.len() == 2
        && transposed.len() == 2
        && transposed[0] == expected[1]
        && transposed[1] == expected[0]
    {
        Ok(())
    } else {
        Err(ModelError::Format(format!(
            "quantized tensor {name} shape mismatch: expected original {expected:?}, got stored transposed {transposed:?}"
        )))
    }
}

pub(crate) fn transpose_2d(tensor: &Tensor) -> ModelResult<Tensor> {
    let dims = tensor.shape().dims();
    if dims.len() != 2 {
        return Err(ModelError::Format(format!(
            "transpose_2d requires rank 2 tensor, got shape {dims:?}"
        )));
    }

    let rows = dims[0];
    let cols = dims[1];
    let mut data = vec![0.0; rows * cols];

    for row in 0..rows {
        for col in 0..cols {
            data[col * rows + row] = tensor.as_slice()[row * cols + col];
        }
    }

    Ok(Tensor::from_vec(Shape::new([cols, rows])?, data)?)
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
    fn file_backed_q4_linear_can_stream_by_row_windows() {
        let rows = 5usize;
        let inner = 64usize;
        let cols = 3usize;
        let quantized = (0..rows * inner)
            .map(|index| (index % 15) as i8 - 7)
            .collect::<Vec<_>>();
        let lhs = quantized
            .iter()
            .map(|value| *value as f32 * 0.5)
            .collect::<Vec<_>>();
        let rhs_values = (0..inner * cols)
            .map(|index| (index % 11) as f32 * 0.03 - 0.12)
            .collect::<Vec<_>>();
        let rhs = Tensor::from_vec(Shape::new([inner, cols]).unwrap(), rhs_values.clone()).unwrap();
        let blocks = gguf_q4_0_blocks(&quantized);
        let path = write_temp_file(&blocks);
        let file = File::open(&path).unwrap();
        let linear = FileBackedGgufLinear {
            file: Arc::new(Mutex::new(file)),
            transposed_shape: Shape::new([rows, inner]).unwrap(),
            format: FileBackedGgufTensorFormat::Q4_0,
            absolute_offset: 0,
            byte_len: blocks.len() as u64,
        };
        let mut expected = vec![0.0; rows * cols];

        ferrum_kernels_cpu::matmul_f32(&lhs, &rhs_values, &mut expected, rows, inner, cols)
            .unwrap();
        let actual = linear
            .matmul_f32_rhs_with_max_window_bytes(&rhs, ThreadPoolConfig::new(2), 72)
            .unwrap();

        assert_close(actual.as_slice(), &expected, 1.0e-5);
        drop(linear);
        let _ = std::fs::remove_file(path);
    }

    fn gguf_q4_0_blocks(values: &[i8]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(values.len().div_ceil(32) * GGUF_Q4_0_BLOCK_BYTES);
        for chunk in values.chunks(32) {
            bytes.extend_from_slice(&0x3800u16.to_le_bytes());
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

    fn encode_gguf_q4_0_nibble(value: i8) -> u8 {
        (i16::from(value) + 8).clamp(0, 15) as u8
    }

    fn write_temp_file(bytes: &[u8]) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!(
            "ferrum-model-file-backed-linear-{}-{}.bin",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::write(&path, bytes).unwrap();
        path
    }
}
