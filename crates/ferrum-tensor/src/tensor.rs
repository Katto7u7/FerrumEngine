use crate::{Layout, Shape, Strides, TensorError, TensorResult};
use ferrum_core::{DType, Device};
use ferrum_kernels_cpu::{
    add_f32, matmul_f32_auto, matmul_f32_parallel, mul_f32, rms_norm_f32, softmax_rows_f32,
    SimdBackend, ThreadPoolConfig,
};

#[derive(Debug, Clone)]
pub struct Tensor {
    shape: Shape,
    strides: Strides,
    data: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct TensorView<'a> {
    shape: Shape,
    strides: Strides,
    data: &'a [f32],
    offset: usize,
}

impl Tensor {
    pub fn zeros(shape: Shape) -> Self {
        let len = shape.num_elements();
        let strides = Strides::contiguous(&shape);

        Self {
            shape,
            strides,
            data: vec![0.0; len],
        }
    }

    pub fn from_vec(shape: Shape, data: Vec<f32>) -> TensorResult<Self> {
        if data.len() != shape.num_elements() {
            return Err(TensorError::InvalidShape(format!(
                "data length {} does not match shape {} with {} elements",
                data.len(),
                shape,
                shape.num_elements()
            )));
        }

        let strides = Strides::contiguous(&shape);
        Ok(Self {
            shape,
            strides,
            data,
        })
    }

    pub fn from_slice(shape: Shape, data: &[f32]) -> TensorResult<Self> {
        Self::from_vec(shape, data.to_vec())
    }

    pub fn dtype(&self) -> DType {
        DType::F32
    }

    pub fn device(&self) -> Device {
        Device::Cpu
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    pub fn strides(&self) -> &Strides {
        &self.strides
    }

    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }

    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        &mut self.data
    }

    pub fn layout(&self) -> Layout {
        if self.is_contiguous() {
            Layout::RowMajorContiguous
        } else {
            Layout::Strided
        }
    }

    pub fn is_contiguous(&self) -> bool {
        self.strides == Strides::contiguous(&self.shape)
    }

    pub fn get(&self, index: &[usize]) -> TensorResult<f32> {
        let offset = linear_offset(&self.shape, &self.strides, 0, index)?;
        Ok(self.data[offset])
    }

    pub fn set(&mut self, index: &[usize], value: f32) -> TensorResult<()> {
        let offset = linear_offset(&self.shape, &self.strides, 0, index)?;
        self.data[offset] = value;
        Ok(())
    }

    pub fn reshape(&self, shape: Shape) -> TensorResult<Self> {
        if self.shape.num_elements() != shape.num_elements() {
            return Err(TensorError::ShapeMismatch {
                left: self.shape.dims().to_vec(),
                right: shape.dims().to_vec(),
            });
        }

        Self::from_vec(shape, self.data.clone())
    }

    pub fn view(
        &self,
        shape: Shape,
        strides: Strides,
        offset: usize,
    ) -> TensorResult<TensorView<'_>> {
        validate_view_bounds(self.data.len(), &shape, &strides, offset)?;
        Ok(TensorView {
            shape,
            strides,
            data: &self.data,
            offset,
        })
    }

    pub fn row(&self, row: usize) -> TensorResult<TensorView<'_>> {
        ensure_rank(&self.shape, 2)?;

        let rows = self.shape.dims()[0];
        let cols = self.shape.dims()[1];
        if row >= rows {
            return Err(TensorError::IndexOutOfBounds {
                index: vec![row],
                shape: vec![rows],
            });
        }

        let offset = row * self.strides.values()[0];
        let shape = Shape::new([cols])?;
        let strides = Strides::new([self.strides.values()[1]], 1)?;
        self.view(shape, strides, offset)
    }

    pub fn add(&self, rhs: &Self) -> TensorResult<Self> {
        ensure_same_shape(&self.shape, &rhs.shape)?;
        ensure_contiguous(self)?;
        ensure_contiguous(rhs)?;

        let mut out = Self::zeros(self.shape.clone());
        add_f32(self.as_slice(), rhs.as_slice(), out.as_mut_slice())?;
        Ok(out)
    }

    pub fn mul(&self, rhs: &Self) -> TensorResult<Self> {
        ensure_same_shape(&self.shape, &rhs.shape)?;
        ensure_contiguous(self)?;
        ensure_contiguous(rhs)?;

        let mut out = Self::zeros(self.shape.clone());
        mul_f32(self.as_slice(), rhs.as_slice(), out.as_mut_slice())?;
        Ok(out)
    }

    pub fn matmul(&self, rhs: &Self) -> TensorResult<Self> {
        self.matmul_with_threads(rhs, ThreadPoolConfig::new(1))
    }

    pub fn matmul_simd(&self, rhs: &Self) -> TensorResult<(Self, SimdBackend)> {
        let (rows, inner, cols) = self.matmul_dims(rhs)?;
        let mut out = Self::zeros(Shape::new([rows, cols])?);
        let backend = matmul_f32_auto(
            self.as_slice(),
            rhs.as_slice(),
            out.as_mut_slice(),
            rows,
            inner,
            cols,
        )?;

        Ok((out, backend))
    }

    pub fn matmul_parallel(&self, rhs: &Self, thread_count: usize) -> TensorResult<Self> {
        self.matmul_with_threads(rhs, ThreadPoolConfig::new(thread_count))
    }

    pub fn matmul_with_threads(&self, rhs: &Self, config: ThreadPoolConfig) -> TensorResult<Self> {
        let (rows, inner, cols) = self.matmul_dims(rhs)?;
        let mut out = Self::zeros(Shape::new([rows, cols])?);
        matmul_f32_parallel(
            self.as_slice(),
            rhs.as_slice(),
            out.as_mut_slice(),
            rows,
            inner,
            cols,
            config,
        )?;
        Ok(out)
    }

    fn matmul_dims(&self, rhs: &Self) -> TensorResult<(usize, usize, usize)> {
        ensure_rank(&self.shape, 2)?;
        ensure_rank(&rhs.shape, 2)?;
        ensure_contiguous(self)?;
        ensure_contiguous(rhs)?;

        let rows = self.shape.dims()[0];
        let inner = self.shape.dims()[1];
        let rhs_inner = rhs.shape.dims()[0];
        let cols = rhs.shape.dims()[1];

        if inner != rhs_inner {
            return Err(TensorError::ShapeMismatch {
                left: self.shape.dims().to_vec(),
                right: rhs.shape.dims().to_vec(),
            });
        }

        Ok((rows, inner, cols))
    }

    pub fn softmax_last_dim(&self) -> TensorResult<Self> {
        ensure_contiguous(self)?;

        let cols = *self.shape.dims().last().expect("shape rank is non-zero");
        let rows = self.shape.num_elements() / cols;
        let mut out = Self::zeros(self.shape.clone());

        softmax_rows_f32(self.as_slice(), out.as_mut_slice(), rows, cols)?;
        Ok(out)
    }

    pub fn rms_norm(&self, weight: &Self, epsilon: f32) -> TensorResult<Self> {
        ensure_rank(&weight.shape, 1)?;
        ensure_contiguous(self)?;
        ensure_contiguous(weight)?;

        let cols = *self.shape.dims().last().expect("shape rank is non-zero");
        if weight.shape.dims()[0] != cols {
            return Err(TensorError::ShapeMismatch {
                left: vec![cols],
                right: weight.shape.dims().to_vec(),
            });
        }

        let rows = self.shape.num_elements() / cols;
        let mut out = Self::zeros(self.shape.clone());
        rms_norm_f32(
            self.as_slice(),
            weight.as_slice(),
            out.as_mut_slice(),
            rows,
            cols,
            epsilon,
        )?;
        Ok(out)
    }
}

impl<'a> TensorView<'a> {
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    pub fn strides(&self) -> &Strides {
        &self.strides
    }

    pub fn offset(&self) -> usize {
        self.offset
    }

    pub fn layout(&self) -> Layout {
        if self.is_contiguous() {
            Layout::RowMajorContiguous
        } else {
            Layout::Strided
        }
    }

    pub fn is_contiguous(&self) -> bool {
        self.strides == Strides::contiguous(&self.shape)
    }

    pub fn get(&self, index: &[usize]) -> TensorResult<f32> {
        let offset = linear_offset(&self.shape, &self.strides, self.offset, index)?;
        Ok(self.data[offset])
    }
}

fn ensure_same_shape(left: &Shape, right: &Shape) -> TensorResult<()> {
    if left == right {
        Ok(())
    } else {
        Err(TensorError::ShapeMismatch {
            left: left.dims().to_vec(),
            right: right.dims().to_vec(),
        })
    }
}

fn ensure_rank(shape: &Shape, expected: usize) -> TensorResult<()> {
    if shape.rank() == expected {
        Ok(())
    } else {
        Err(TensorError::RankMismatch {
            expected,
            actual: shape.rank(),
        })
    }
}

fn ensure_contiguous(tensor: &Tensor) -> TensorResult<()> {
    if tensor.is_contiguous() {
        Ok(())
    } else {
        Err(TensorError::NonContiguous)
    }
}

fn linear_offset(
    shape: &Shape,
    strides: &Strides,
    base_offset: usize,
    index: &[usize],
) -> TensorResult<usize> {
    if index.len() != shape.rank() {
        return Err(TensorError::RankMismatch {
            expected: shape.rank(),
            actual: index.len(),
        });
    }

    let mut offset = base_offset;
    for ((axis_index, dim), stride) in index
        .iter()
        .zip(shape.dims().iter())
        .zip(strides.values().iter())
    {
        if *axis_index >= *dim {
            return Err(TensorError::IndexOutOfBounds {
                index: index.to_vec(),
                shape: shape.dims().to_vec(),
            });
        }

        let axis_offset = axis_index
            .checked_mul(*stride)
            .ok_or_else(|| TensorError::InvalidView("offset multiplication overflow".to_owned()))?;
        offset = offset
            .checked_add(axis_offset)
            .ok_or_else(|| TensorError::InvalidView("offset addition overflow".to_owned()))?;
    }

    Ok(offset)
}

fn validate_view_bounds(
    storage_len: usize,
    shape: &Shape,
    strides: &Strides,
    offset: usize,
) -> TensorResult<()> {
    if strides.values().len() != shape.rank() {
        return Err(TensorError::RankMismatch {
            expected: shape.rank(),
            actual: strides.values().len(),
        });
    }

    if offset >= storage_len {
        return Err(TensorError::InvalidView(format!(
            "offset {offset} is outside storage length {storage_len}"
        )));
    }

    let mut max_offset = offset;
    for (dim, stride) in shape.dims().iter().zip(strides.values().iter()) {
        let extent = (dim - 1)
            .checked_mul(*stride)
            .ok_or_else(|| TensorError::InvalidView("view extent overflow".to_owned()))?;
        max_offset = max_offset
            .checked_add(extent)
            .ok_or_else(|| TensorError::InvalidView("view bound overflow".to_owned()))?;
    }

    if max_offset >= storage_len {
        return Err(TensorError::InvalidView(format!(
            "view max offset {max_offset} exceeds storage length {storage_len}"
        )));
    }

    Ok(())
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
    fn tensor_from_vec_validates_length() {
        let err = Tensor::from_vec(Shape::new([2, 2]).unwrap(), vec![1.0, 2.0]).unwrap_err();

        assert!(err.to_string().contains("data length"));
    }

    #[test]
    fn tensor_get_and_set_use_shape_indices() {
        let mut tensor = Tensor::from_vec(
            Shape::new([2, 3]).unwrap(),
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        )
        .unwrap();

        assert_eq!(tensor.get(&[1, 2]).unwrap(), 6.0);
        tensor.set(&[0, 1], 9.0).unwrap();
        assert_eq!(tensor.get(&[0, 1]).unwrap(), 9.0);
    }

    #[test]
    fn reshape_preserves_elements() {
        let tensor = Tensor::from_vec(
            Shape::new([2, 3]).unwrap(),
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        )
        .unwrap();

        let reshaped = tensor.reshape(Shape::new([3, 2]).unwrap()).unwrap();

        assert_eq!(reshaped.shape().dims(), &[3, 2]);
        assert_close(reshaped.as_slice(), tensor.as_slice());
    }

    #[test]
    fn row_returns_strided_view_into_tensor() {
        let tensor = Tensor::from_vec(
            Shape::new([2, 3]).unwrap(),
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        )
        .unwrap();

        let row = tensor.row(1).unwrap();

        assert_eq!(row.shape().dims(), &[3]);
        assert_eq!(row.get(&[0]).unwrap(), 4.0);
        assert_eq!(row.get(&[2]).unwrap(), 6.0);
    }

    #[test]
    fn view_rejects_out_of_bounds_extent() {
        let tensor = Tensor::from_vec(Shape::new([4]).unwrap(), vec![1.0, 2.0, 3.0, 4.0]).unwrap();

        let err = tensor
            .view(Shape::new([3]).unwrap(), Strides::new([2], 1).unwrap(), 1)
            .unwrap_err();

        assert!(err.to_string().contains("exceeds storage"));
    }

    #[test]
    fn add_and_mul_match_scalar_reference() {
        let lhs = Tensor::from_vec(Shape::new([3]).unwrap(), vec![1.0, 2.0, 3.0]).unwrap();
        let rhs = Tensor::from_vec(Shape::new([3]).unwrap(), vec![4.0, 5.0, 6.0]).unwrap();

        assert_close(lhs.add(&rhs).unwrap().as_slice(), &[5.0, 7.0, 9.0]);
        assert_close(lhs.mul(&rhs).unwrap().as_slice(), &[4.0, 10.0, 18.0]);
    }

    #[test]
    fn matmul_matches_reference() {
        let lhs = Tensor::from_vec(
            Shape::new([2, 3]).unwrap(),
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        )
        .unwrap();
        let rhs = Tensor::from_vec(
            Shape::new([3, 2]).unwrap(),
            vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
        )
        .unwrap();

        let out = lhs.matmul(&rhs).unwrap();

        assert_eq!(out.shape().dims(), &[2, 2]);
        assert_close(out.as_slice(), &[58.0, 64.0, 139.0, 154.0]);
    }

    #[test]
    fn matmul_parallel_matches_scalar() {
        let lhs = Tensor::from_vec(
            Shape::new([7, 5]).unwrap(),
            (0..35).map(|index| index as f32 * 0.1 - 1.0).collect(),
        )
        .unwrap();
        let rhs = Tensor::from_vec(
            Shape::new([5, 4]).unwrap(),
            (0..20).map(|index| index as f32 * -0.2 + 0.5).collect(),
        )
        .unwrap();

        let scalar = lhs.matmul(&rhs).unwrap();
        let parallel = lhs.matmul_parallel(&rhs, 3).unwrap();

        assert_close(parallel.as_slice(), scalar.as_slice());
    }

    #[test]
    fn matmul_simd_matches_scalar() {
        let lhs = Tensor::from_vec(
            Shape::new([5, 17]).unwrap(),
            (0..85).map(|index| index as f32 * 0.03 - 0.7).collect(),
        )
        .unwrap();
        let rhs = Tensor::from_vec(
            Shape::new([17, 6]).unwrap(),
            (0..102).map(|index| index as f32 * -0.02 + 0.4).collect(),
        )
        .unwrap();

        let scalar = lhs.matmul(&rhs).unwrap();
        let (simd, backend) = lhs.matmul_simd(&rhs).unwrap();

        assert!(matches!(
            backend,
            SimdBackend::Scalar | SimdBackend::Avx2Fma
        ));
        assert_close(simd.as_slice(), scalar.as_slice());
    }

    #[test]
    fn softmax_last_dim_normalizes_rows() {
        let tensor = Tensor::from_vec(
            Shape::new([2, 3]).unwrap(),
            vec![1.0, 2.0, 3.0, 1.0, 1.0, 1.0],
        )
        .unwrap();

        let out = tensor.softmax_last_dim().unwrap();

        assert!((out.as_slice()[0..3].iter().sum::<f32>() - 1.0).abs() < 1.0e-6);
        assert_close(&out.as_slice()[3..], &[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]);
    }

    #[test]
    fn rms_norm_matches_reference() {
        let tensor = Tensor::from_vec(Shape::new([1, 2]).unwrap(), vec![3.0, 4.0]).unwrap();
        let weight = Tensor::from_vec(Shape::new([2]).unwrap(), vec![1.0, 2.0]).unwrap();

        let out = tensor.rms_norm(&weight, 0.0).unwrap();

        let mean_square = (9.0_f32 + 16.0) / 2.0;
        let scale = mean_square.sqrt().recip();
        assert_close(out.as_slice(), &[3.0 * scale, 4.0 * scale * 2.0]);
    }
}
