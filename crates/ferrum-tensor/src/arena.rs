use crate::{Tensor, TensorError, TensorResult};

#[derive(Debug, Default)]
pub struct TensorArena {
    free: Vec<Vec<f32>>,
}

#[derive(Debug)]
pub struct ArenaBuffer {
    data: Vec<f32>,
}

impl TensorArena {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn available_buffers(&self) -> usize {
        self.free.len()
    }

    pub fn acquire(&mut self, len: usize) -> TensorResult<ArenaBuffer> {
        if len == 0 {
            return Err(TensorError::InvalidShape(
                "arena buffers must have at least one element".to_owned(),
            ));
        }

        let buffer_index = self.free.iter().position(|buffer| buffer.capacity() >= len);

        let mut data = if let Some(index) = buffer_index {
            self.free.swap_remove(index)
        } else {
            Vec::with_capacity(len)
        };

        data.resize(len, 0.0);
        Ok(ArenaBuffer { data })
    }

    pub fn recycle(&mut self, mut buffer: ArenaBuffer) {
        buffer.data.clear();
        self.free.push(buffer.data);
    }
}

impl ArenaBuffer {
    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn capacity(&self) -> usize {
        self.data.capacity()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }

    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        &mut self.data
    }

    pub fn fill(&mut self, value: f32) {
        self.data.fill(value);
    }

    pub fn into_tensor(self, shape: crate::Shape) -> TensorResult<Tensor> {
        Tensor::from_vec(shape, self.data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Shape;

    #[test]
    fn arena_reuses_recycled_buffer_capacity() {
        let mut arena = TensorArena::new();
        let mut first = arena.acquire(4).unwrap();
        first.as_mut_slice()[0] = 9.0;
        let capacity = first.capacity();

        arena.recycle(first);
        assert_eq!(arena.available_buffers(), 1);

        let second = arena.acquire(2).unwrap();

        assert!(second.capacity() >= capacity);
        assert_eq!(second.as_slice(), &[0.0, 0.0]);
    }

    #[test]
    fn arena_buffer_can_become_tensor() {
        let mut arena = TensorArena::new();
        let mut buffer = arena.acquire(3).unwrap();
        buffer.as_mut_slice().copy_from_slice(&[1.0, 2.0, 3.0]);

        let tensor = buffer.into_tensor(Shape::new([3]).unwrap()).unwrap();

        assert_eq!(tensor.as_slice(), &[1.0, 2.0, 3.0]);
    }
}
