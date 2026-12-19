use ash::vk;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SgpuError {
    NotInitialized,
    Vulkan(vk::Result),
    Allocation(String),
    InvalidInput(String),
}

impl SgpuError {
    pub(crate) fn invalid(message: impl Into<String>) -> Self {
        Self::InvalidInput(message.into())
    }
}

impl From<vk::Result> for SgpuError {
    fn from(result: vk::Result) -> Self {
        Self::Vulkan(result)
    }
}

impl std::fmt::Display for SgpuError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotInitialized => write!(f, "sgpu is not initialized"),
            Self::Vulkan(result) => write!(f, "Vulkan error: {result:?}"),
            Self::Allocation(message) => write!(f, "allocation failed: {message}"),
            Self::InvalidInput(message) => write!(f, "invalid input: {message}"),
        }
    }
}

impl std::error::Error for SgpuError {}
