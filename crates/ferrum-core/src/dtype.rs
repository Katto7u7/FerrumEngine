use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    F32,
}

impl DType {
    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
        }
    }

    pub const fn size_in_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
        }
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}
