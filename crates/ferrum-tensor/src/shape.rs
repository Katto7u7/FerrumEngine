use crate::{TensorError, TensorResult};
use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Shape {
    dims: Vec<usize>,
    elements: usize,
}

impl Shape {
    pub fn new(dims: impl Into<Vec<usize>>) -> TensorResult<Self> {
        let dims = dims.into();

        if dims.is_empty() {
            return Err(TensorError::InvalidShape(
                "rank must be greater than zero".to_owned(),
            ));
        }

        let mut elements = 1usize;
        for dim in &dims {
            if *dim == 0 {
                return Err(TensorError::InvalidShape(
                    "dimensions must be greater than zero".to_owned(),
                ));
            }
            elements = elements
                .checked_mul(*dim)
                .ok_or_else(|| TensorError::InvalidShape("element count overflow".to_owned()))?;
        }

        Ok(Self { dims, elements })
    }

    pub fn dims(&self) -> &[usize] {
        &self.dims
    }

    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    pub fn num_elements(&self) -> usize {
        self.elements
    }

    pub fn dim(&self, axis: usize) -> Option<usize> {
        self.dims.get(axis).copied()
    }
}

impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut dims = self.dims.iter();
        if let Some(first) = dims.next() {
            write!(f, "{first}")?;
        }
        for dim in dims {
            write!(f, "x{dim}")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shape_tracks_rank_and_elements() {
        let shape = Shape::new([2, 3, 4]).unwrap();

        assert_eq!(shape.rank(), 3);
        assert_eq!(shape.num_elements(), 24);
        assert_eq!(shape.dims(), &[2, 3, 4]);
        assert_eq!(shape.to_string(), "2x3x4");
    }

    #[test]
    fn shape_rejects_zero_dimensions() {
        let err = Shape::new([2, 0]).unwrap_err();

        assert!(err.to_string().contains("greater than zero"));
    }
}
