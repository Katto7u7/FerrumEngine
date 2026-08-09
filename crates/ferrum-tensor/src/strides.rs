use crate::{Shape, TensorError, TensorResult};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Strides {
    values: Vec<usize>,
}

impl Strides {
    pub fn new(values: impl Into<Vec<usize>>, rank: usize) -> TensorResult<Self> {
        let values = values.into();
        if values.len() != rank {
            return Err(TensorError::RankMismatch {
                expected: rank,
                actual: values.len(),
            });
        }
        Ok(Self { values })
    }

    pub fn contiguous(shape: &Shape) -> Self {
        let mut values = vec![1; shape.rank()];

        if shape.rank() > 1 {
            for axis in (0..shape.rank() - 1).rev() {
                values[axis] = values[axis + 1] * shape.dims()[axis + 1];
            }
        }

        Self { values }
    }

    pub fn values(&self) -> &[usize] {
        &self.values
    }

    pub fn get(&self, axis: usize) -> Option<usize> {
        self.values.get(axis).copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contiguous_strides_are_row_major() {
        let shape = Shape::new([2, 3, 4]).unwrap();
        let strides = Strides::contiguous(&shape);

        assert_eq!(strides.values(), &[12, 4, 1]);
    }
}
