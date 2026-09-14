mod driver;
mod error;

use ferrum_kernels_cpu::{matmul_f32, matmul_q4_f32, matmul_q8_f32};
use std::fmt;
use std::mem::{size_of, size_of_val};

pub use error::{CudaError, CudaResult};
pub use ferrum_kernels_cpu::{MatmulQ4F32Dims, MatmulQ8F32Dims};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudaDeviceInfo {
    pub index: usize,
    pub name: String,
    pub total_memory_bytes: Option<usize>,
    pub compute_capability: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudaRuntime {
    devices: Vec<CudaDeviceInfo>,
}

#[derive(Debug, Clone)]
pub struct CudaContext {
    handle: driver::CudaContextHandle,
    device: CudaDeviceInfo,
}

#[derive(Debug)]
pub struct CudaDeviceBufferF32 {
    handle: driver::CudaBufferHandle,
    len: usize,
}

#[derive(Debug)]
pub struct CudaDeviceBufferI8 {
    handle: driver::CudaBufferHandle,
    len: usize,
}

#[derive(Debug)]
pub struct CudaDeviceBufferU8 {
    handle: driver::CudaBufferHandle,
    len: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CudaMatmulBackend {
    Cuda,
    CpuFallback { reason: String },
}

impl CudaRuntime {
    pub fn detect() -> CudaResult<Self> {
        Ok(Self {
            devices: driver::detect_devices()?,
        })
    }

    pub fn is_available() -> bool {
        Self::detect().is_ok()
    }

    pub fn devices(&self) -> &[CudaDeviceInfo] {
        &self.devices
    }

    pub fn device_count(&self) -> usize {
        self.devices.len()
    }
}

impl CudaContext {
    pub fn new(device_index: usize) -> CudaResult<Self> {
        let (handle, device) = driver::create_context(device_index)?;
        Ok(Self { handle, device })
    }

    pub fn device(&self) -> &CudaDeviceInfo {
        &self.device
    }

    pub fn alloc_f32(&self, len: usize) -> CudaResult<CudaDeviceBufferF32> {
        Ok(CudaDeviceBufferF32 {
            handle: self.handle.alloc(checked_allocation_bytes::<f32>(len)?)?,
            len,
        })
    }

    pub fn alloc_i8(&self, len: usize) -> CudaResult<CudaDeviceBufferI8> {
        Ok(CudaDeviceBufferI8 {
            handle: self.handle.alloc(checked_allocation_bytes::<i8>(len)?)?,
            len,
        })
    }

    pub fn alloc_u8(&self, len: usize) -> CudaResult<CudaDeviceBufferU8> {
        Ok(CudaDeviceBufferU8 {
            handle: self.handle.alloc(checked_allocation_bytes::<u8>(len)?)?,
            len,
        })
    }

    pub fn copy_from_host_f32(&self, values: &[f32]) -> CudaResult<CudaDeviceBufferF32> {
        let buffer = self.alloc_f32(values.len())?;
        buffer.copy_from_host(values)?;
        Ok(buffer)
    }

    pub fn copy_from_host_i8(&self, values: &[i8]) -> CudaResult<CudaDeviceBufferI8> {
        let buffer = self.alloc_i8(values.len())?;
        buffer.copy_from_host(values)?;
        Ok(buffer)
    }

    pub fn copy_from_host_u8(&self, values: &[u8]) -> CudaResult<CudaDeviceBufferU8> {
        let buffer = self.alloc_u8(values.len())?;
        buffer.copy_from_host(values)?;
        Ok(buffer)
    }
}

impl CudaDeviceBufferF32 {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn bytes(&self) -> usize {
        self.handle.bytes()
    }

    pub fn copy_from_host(&self, values: &[f32]) -> CudaResult<()> {
        ensure_same_len("values", self.len, values.len())?;
        self.handle.copy_from_host(f32_slice_as_bytes(values))
    }

    pub fn copy_to_host(&self) -> CudaResult<Vec<f32>> {
        let mut values = vec![0.0; self.len];
        self.handle
            .copy_to_host(f32_slice_as_bytes_mut(&mut values))?;
        Ok(values)
    }
}

impl CudaDeviceBufferI8 {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn bytes(&self) -> usize {
        self.handle.bytes()
    }

    pub fn copy_from_host(&self, values: &[i8]) -> CudaResult<()> {
        ensure_same_len("values", self.len, values.len())?;
        self.handle.copy_from_host(i8_slice_as_bytes(values))
    }

    pub fn copy_to_host(&self) -> CudaResult<Vec<i8>> {
        let mut values = vec![0; self.len];
        self.handle
            .copy_to_host(i8_slice_as_bytes_mut(&mut values))?;
        Ok(values)
    }
}

impl CudaDeviceBufferU8 {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn bytes(&self) -> usize {
        self.handle.bytes()
    }

    pub fn copy_from_host(&self, values: &[u8]) -> CudaResult<()> {
        ensure_same_len("values", self.len, values.len())?;
        self.handle.copy_from_host(values)
    }

    pub fn copy_to_host(&self) -> CudaResult<Vec<u8>> {
        let mut values = vec![0; self.len];
        self.handle.copy_to_host(&mut values)?;
        Ok(values)
    }
}

impl fmt::Display for CudaMatmulBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cuda => f.write_str("cuda"),
            Self::CpuFallback { .. } => f.write_str("cpu-fallback"),
        }
    }
}

pub fn matmul_q8_f32_cuda(
    context: &CudaContext,
    lhs_values: &[i8],
    lhs_scales: &[f32],
    rhs: &[f32],
    out: &mut [f32],
    dims: MatmulQ8F32Dims,
) -> CudaResult<CudaMatmulBackend> {
    validate_matmul_q8_f32(lhs_values, lhs_scales, rhs, out, dims)?;
    let lhs_values_device = context.copy_from_host_i8(lhs_values)?;
    let lhs_scales_device = context.copy_from_host_f32(lhs_scales)?;
    let rhs_device = context.copy_from_host_f32(rhs)?;
    let out_device = context.alloc_f32(out.len())?;

    context.handle.launch_matmul_q8_f32(
        &lhs_values_device.handle,
        &lhs_scales_device.handle,
        &rhs_device.handle,
        &out_device.handle,
        driver::CudaQuantizedMatmulDims {
            rows: dims.rows,
            inner: dims.inner,
            cols: dims.cols,
            block_size: dims.block_size,
        },
    )?;
    out.copy_from_slice(&out_device.copy_to_host()?);

    Ok(CudaMatmulBackend::Cuda)
}

pub fn matmul_q8_f32_cuda_or_cpu(
    lhs_values: &[i8],
    lhs_scales: &[f32],
    rhs: &[f32],
    out: &mut [f32],
    dims: MatmulQ8F32Dims,
) -> CudaResult<CudaMatmulBackend> {
    validate_matmul_q8_f32(lhs_values, lhs_scales, rhs, out, dims)?;

    match CudaContext::new(0)
        .and_then(|context| matmul_q8_f32_cuda(&context, lhs_values, lhs_scales, rhs, out, dims))
    {
        Ok(backend) => Ok(backend),
        Err(error) => {
            let reason = error.to_string();
            matmul_q8_f32(lhs_values, lhs_scales, rhs, out, dims)?;
            Ok(CudaMatmulBackend::CpuFallback { reason })
        }
    }
}

pub fn matmul_q4_f32_cuda(
    context: &CudaContext,
    lhs_packed_values: &[u8],
    lhs_scales: &[f32],
    rhs: &[f32],
    out: &mut [f32],
    dims: MatmulQ4F32Dims,
) -> CudaResult<CudaMatmulBackend> {
    validate_matmul_q4_f32(lhs_packed_values, lhs_scales, rhs, out, dims)?;
    let lhs_values_device = context.copy_from_host_u8(lhs_packed_values)?;
    let lhs_scales_device = context.copy_from_host_f32(lhs_scales)?;
    let rhs_device = context.copy_from_host_f32(rhs)?;
    let out_device = context.alloc_f32(out.len())?;

    context.handle.launch_matmul_q4_f32(
        &lhs_values_device.handle,
        &lhs_scales_device.handle,
        &rhs_device.handle,
        &out_device.handle,
        driver::CudaQuantizedMatmulDims {
            rows: dims.rows,
            inner: dims.inner,
            cols: dims.cols,
            block_size: dims.block_size,
        },
    )?;
    out.copy_from_slice(&out_device.copy_to_host()?);

    Ok(CudaMatmulBackend::Cuda)
}

pub fn matmul_q4_f32_cuda_or_cpu(
    lhs_packed_values: &[u8],
    lhs_scales: &[f32],
    rhs: &[f32],
    out: &mut [f32],
    dims: MatmulQ4F32Dims,
) -> CudaResult<CudaMatmulBackend> {
    validate_matmul_q4_f32(lhs_packed_values, lhs_scales, rhs, out, dims)?;

    match CudaContext::new(0).and_then(|context| {
        matmul_q4_f32_cuda(&context, lhs_packed_values, lhs_scales, rhs, out, dims)
    }) {
        Ok(backend) => Ok(backend),
        Err(error) => {
            let reason = error.to_string();
            matmul_q4_f32(lhs_packed_values, lhs_scales, rhs, out, dims)?;
            Ok(CudaMatmulBackend::CpuFallback { reason })
        }
    }
}

pub fn matmul_f32_cuda(
    context: &CudaContext,
    lhs: &[f32],
    rhs: &[f32],
    out: &mut [f32],
    rows: usize,
    inner: usize,
    cols: usize,
) -> CudaResult<CudaMatmulBackend> {
    validate_matmul_f32(lhs, rhs, out, rows, inner, cols)?;
    let lhs_device = context.copy_from_host_f32(lhs)?;
    let rhs_device = context.copy_from_host_f32(rhs)?;
    let out_device = context.alloc_f32(out.len())?;

    context.handle.launch_matmul_f32(
        &lhs_device.handle,
        &rhs_device.handle,
        &out_device.handle,
        rows,
        inner,
        cols,
    )?;
    out.copy_from_slice(&out_device.copy_to_host()?);

    Ok(CudaMatmulBackend::Cuda)
}

pub fn matmul_f32_cuda_or_cpu(
    lhs: &[f32],
    rhs: &[f32],
    out: &mut [f32],
    rows: usize,
    inner: usize,
    cols: usize,
) -> CudaResult<CudaMatmulBackend> {
    validate_matmul_f32(lhs, rhs, out, rows, inner, cols)?;

    match CudaContext::new(0)
        .and_then(|context| matmul_f32_cuda(&context, lhs, rhs, out, rows, inner, cols))
    {
        Ok(backend) => Ok(backend),
        Err(error) => {
            let reason = error.to_string();
            matmul_f32(lhs, rhs, out, rows, inner, cols)?;
            Ok(CudaMatmulBackend::CpuFallback { reason })
        }
    }
}

fn checked_allocation_bytes<T>(len: usize) -> CudaResult<usize> {
    len.checked_mul(size_of::<T>())
        .ok_or_else(|| CudaError::InvalidInput("CUDA allocation size overflow".to_owned()))
}

fn checked_matrix_len(rows: usize, cols: usize) -> CudaResult<usize> {
    rows.checked_mul(cols)
        .ok_or(CudaError::InvalidDimensions("matrix length overflow"))
}

fn validate_matmul_f32(
    lhs: &[f32],
    rhs: &[f32],
    out: &mut [f32],
    rows: usize,
    inner: usize,
    cols: usize,
) -> CudaResult<()> {
    if rows == 0 || inner == 0 || cols == 0 {
        return Err(CudaError::InvalidDimensions(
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
) -> CudaResult<()> {
    if dims.rows == 0 || dims.inner == 0 || dims.cols == 0 || dims.block_size == 0 {
        return Err(CudaError::InvalidDimensions(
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
    ensure_finite_scales("matmul_q8_f32", lhs_scales)
}

fn validate_matmul_q4_f32(
    lhs_packed_values: &[u8],
    lhs_scales: &[f32],
    rhs: &[f32],
    out: &mut [f32],
    dims: MatmulQ4F32Dims,
) -> CudaResult<()> {
    if dims.rows == 0 || dims.inner == 0 || dims.cols == 0 || dims.block_size == 0 {
        return Err(CudaError::InvalidDimensions(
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
    ensure_finite_scales("matmul_q4_f32", lhs_scales)
}

fn ensure_finite_scales(operation: &'static str, scales: &[f32]) -> CudaResult<()> {
    if scales.iter().all(|scale| scale.is_finite()) {
        Ok(())
    } else {
        Err(CudaError::InvalidInput(format!(
            "{operation} scales must be finite"
        )))
    }
}

fn ensure_same_len(argument: &'static str, expected: usize, actual: usize) -> CudaResult<()> {
    if expected == actual {
        Ok(())
    } else {
        Err(CudaError::LengthMismatch {
            argument,
            expected,
            actual,
        })
    }
}

fn i8_slice_as_bytes(values: &[i8]) -> &[u8] {
    let byte_len = size_of_val(values);
    // SAFETY: `i8` has no invalid bit patterns for byte reads, and the slice
    // length is converted exactly to bytes.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), byte_len) }
}

fn i8_slice_as_bytes_mut(values: &mut [i8]) -> &mut [u8] {
    let byte_len = size_of_val(values);
    // SAFETY: the mutable i8 slice is uniquely borrowed and reinterpreted as
    // the same contiguous memory region in bytes.
    unsafe { std::slice::from_raw_parts_mut(values.as_mut_ptr().cast::<u8>(), byte_len) }
}

fn f32_slice_as_bytes(values: &[f32]) -> &[u8] {
    let byte_len = size_of_val(values);
    // SAFETY: `f32` has no invalid bit patterns for byte reads, and the slice
    // length is converted exactly to bytes.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), byte_len) }
}

fn f32_slice_as_bytes_mut(values: &mut [f32]) -> &mut [u8] {
    let byte_len = size_of_val(values);
    // SAFETY: the mutable f32 slice is uniquely borrowed and reinterpreted as
    // the same contiguous memory region in bytes.
    unsafe { std::slice::from_raw_parts_mut(values.as_mut_ptr().cast::<u8>(), byte_len) }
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
    fn runtime_detection_is_nonfatal() {
        let _ = CudaRuntime::detect();
    }

    #[test]
    fn cuda_or_cpu_matmul_matches_cpu_reference() {
        let lhs = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let rhs = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
        let mut out = [0.0; 4];

        let backend = matmul_f32_cuda_or_cpu(&lhs, &rhs, &mut out, 2, 3, 2).unwrap();

        assert!(matches!(
            backend,
            CudaMatmulBackend::Cuda | CudaMatmulBackend::CpuFallback { .. }
        ));
        assert_close(&out, &[58.0, 64.0, 139.0, 154.0]);
    }

    #[test]
    fn cuda_or_cpu_matmul_validates_shapes() {
        let mut out = [0.0; 4];

        let error = matmul_f32_cuda_or_cpu(&[1.0], &[1.0], &mut out, 2, 3, 2).unwrap_err();

        assert!(matches!(error, CudaError::LengthMismatch { .. }));
    }

    #[test]
    fn cuda_or_cpu_q8_matmul_matches_cpu_reference() {
        let lhs_values = [1, 2, 3, 4, 5, 6];
        let lhs_scales = [1.0];
        let rhs = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
        let mut out = [0.0; 4];

        let backend = matmul_q8_f32_cuda_or_cpu(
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

        assert!(matches!(
            backend,
            CudaMatmulBackend::Cuda | CudaMatmulBackend::CpuFallback { .. }
        ));
        assert_close(&out, &[58.0, 64.0, 139.0, 154.0]);
    }

    #[test]
    fn cuda_or_cpu_q4_matmul_matches_cpu_reference() {
        let lhs_packed_values = [pack_q4_pair(1, 2), pack_q4_pair(3, 4), pack_q4_pair(5, 6)];
        let lhs_scales = [1.0];
        let rhs = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
        let mut out = [0.0; 4];

        let backend = matmul_q4_f32_cuda_or_cpu(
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

        assert!(matches!(
            backend,
            CudaMatmulBackend::Cuda | CudaMatmulBackend::CpuFallback { .. }
        ));
        assert_close(&out, &[58.0, 64.0, 139.0, 154.0]);
    }

    #[test]
    fn device_buffer_round_trip_when_cuda_is_available() {
        let Ok(context) = CudaContext::new(0) else {
            return;
        };

        let values = [1.0, -2.5, 3.25, 4.0];
        let buffer = context.copy_from_host_f32(&values).unwrap();
        let round_trip = buffer.copy_to_host().unwrap();

        assert_close(&round_trip, &values);
    }

    #[test]
    fn quantized_device_buffers_round_trip_when_cuda_is_available() {
        let Ok(context) = CudaContext::new(0) else {
            return;
        };

        let q8_values = [1, -2, 3, -4];
        let q8_buffer = context.copy_from_host_i8(&q8_values).unwrap();
        assert_eq!(q8_buffer.copy_to_host().unwrap(), q8_values);

        let q4_values = [0x21, 0xf3, 0x70];
        let q4_buffer = context.copy_from_host_u8(&q4_values).unwrap();
        assert_eq!(q4_buffer.copy_to_host().unwrap(), q4_values);
    }

    #[test]
    fn direct_cuda_matmul_matches_cpu_when_cuda_is_available() {
        let Ok(context) = CudaContext::new(0) else {
            return;
        };
        let lhs = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let rhs = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
        let mut out = [0.0; 4];

        let backend = matmul_f32_cuda(&context, &lhs, &rhs, &mut out, 2, 3, 2).unwrap();

        assert_eq!(backend, CudaMatmulBackend::Cuda);
        assert_close(&out, &[58.0, 64.0, 139.0, 154.0]);
    }

    #[test]
    fn direct_cuda_q8_matmul_matches_cpu_when_cuda_is_available() {
        let Ok(context) = CudaContext::new(0) else {
            return;
        };
        let lhs_values = [1, 2, 3, 4, 5, 6];
        let lhs_scales = [1.0];
        let rhs = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
        let mut out = [0.0; 4];

        let backend = matmul_q8_f32_cuda(
            &context,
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

        assert_eq!(backend, CudaMatmulBackend::Cuda);
        assert_close(&out, &[58.0, 64.0, 139.0, 154.0]);
    }

    #[test]
    fn direct_cuda_q4_matmul_matches_cpu_when_cuda_is_available() {
        let Ok(context) = CudaContext::new(0) else {
            return;
        };
        let lhs_packed_values = [pack_q4_pair(1, 2), pack_q4_pair(3, 4), pack_q4_pair(5, 6)];
        let lhs_scales = [1.0];
        let rhs = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
        let mut out = [0.0; 4];

        let backend = matmul_q4_f32_cuda(
            &context,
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

        assert_eq!(backend, CudaMatmulBackend::Cuda);
        assert_close(&out, &[58.0, 64.0, 139.0, 154.0]);
    }

    fn pack_q4_pair(first: i8, second: i8) -> u8 {
        ((second as u8 & 0x0f) << 4) | (first as u8 & 0x0f)
    }
}
