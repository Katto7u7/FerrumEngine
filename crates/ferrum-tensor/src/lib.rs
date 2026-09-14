mod arena;
mod error;
mod layout;
mod shape;
mod strides;
mod tensor;

pub use arena::{ArenaBuffer, TensorArena};
pub use error::{TensorError, TensorResult};
pub use ferrum_kernels_cpu::SimdBackend;
pub use layout::Layout;
pub use shape::Shape;
pub use strides::Strides;
pub use tensor::{Tensor, TensorView};
