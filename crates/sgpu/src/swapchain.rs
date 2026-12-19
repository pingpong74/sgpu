use crate::{
    Format, Image, ImageUsage,
    backend::{InnerSwapchain, Surface},
};

#[derive(Clone, Copy)]
pub struct SwapchainDescription {
    pub format: Format,
    pub frames_in_flight: u32,
    pub width: u32,
    pub height: u32,
    pub present_mode: PresentMode,
    /// Minimum swapchain image count. `None` requests `frames_in_flight + 1`.
    pub image_count: Option<u32>,
    pub composite_alpha: CompositeAlpha,
    pub clipped: bool,
    /// Usage flags requested for swapchain images. Unsupported flags are
    /// dropped against the surface's supported usage.
    pub image_usage: ImageUsage,
}

impl Default for SwapchainDescription {
    fn default() -> Self {
        Self {
            format: Format::Rgba8Unorm,
            frames_in_flight: 1,
            width: 0,
            height: 0,
            present_mode: PresentMode::Auto,
            image_count: None,
            composite_alpha: CompositeAlpha::Opaque,
            clipped: true,
            image_usage: ImageUsage::COLOR_ATTACHMENT | ImageUsage::TRANSFER_DST,
        }
    }
}

/// Present mode requested for a swapchain. `Auto` preserves sgpu's historical
/// default: mailbox when the surface supports it, FIFO otherwise.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum PresentMode {
    #[default]
    Auto,
    Immediate,
    Mailbox,
    Fifo,
    FifoRelaxed,
}

impl PresentMode {
    pub(crate) fn to_vk(self) -> Option<ash::vk::PresentModeKHR> {
        match self {
            Self::Auto => None,
            Self::Immediate => Some(ash::vk::PresentModeKHR::IMMEDIATE),
            Self::Mailbox => Some(ash::vk::PresentModeKHR::MAILBOX),
            Self::Fifo => Some(ash::vk::PresentModeKHR::FIFO),
            Self::FifoRelaxed => Some(ash::vk::PresentModeKHR::FIFO_RELAXED),
        }
    }

    pub(crate) fn from_vk(mode: ash::vk::PresentModeKHR) -> Option<Self> {
        match mode {
            ash::vk::PresentModeKHR::IMMEDIATE => Some(Self::Immediate),
            ash::vk::PresentModeKHR::MAILBOX => Some(Self::Mailbox),
            ash::vk::PresentModeKHR::FIFO => Some(Self::Fifo),
            ash::vk::PresentModeKHR::FIFO_RELAXED => Some(Self::FifoRelaxed),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum CompositeAlpha {
    #[default]
    Opaque,
    PreMultiplied,
    PostMultiplied,
    Inherit,
}

impl CompositeAlpha {
    pub(crate) fn to_vk(self) -> ash::vk::CompositeAlphaFlagsKHR {
        match self {
            Self::Opaque => ash::vk::CompositeAlphaFlagsKHR::OPAQUE,
            Self::PreMultiplied => ash::vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
            Self::PostMultiplied => ash::vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
            Self::Inherit => ash::vk::CompositeAlphaFlagsKHR::INHERIT,
        }
    }
}

/// Error returned by the fallible swapchain acquire/present methods.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SwapchainError {
    OutOfDate,
    Suboptimal,
    SurfaceLost,
    Timeout,
    NotReady,
    DeviceLost,
    OutOfMemory,
    FullScreenExclusiveLost,
    /// The submitted command buffer did not carry the present signal.
    /// Call [`crate::CommandBuffer::signal_present_on_submit`] before submitting it.
    PresentNotSignaled,
    Other,
}

impl SwapchainError {
    pub(crate) fn from_vk(error: ash::vk::Result) -> Self {
        match error {
            ash::vk::Result::ERROR_OUT_OF_DATE_KHR => Self::OutOfDate,
            ash::vk::Result::SUBOPTIMAL_KHR => Self::Suboptimal,
            ash::vk::Result::ERROR_SURFACE_LOST_KHR => Self::SurfaceLost,
            ash::vk::Result::TIMEOUT => Self::Timeout,
            ash::vk::Result::NOT_READY => Self::NotReady,
            ash::vk::Result::ERROR_DEVICE_LOST => Self::DeviceLost,
            ash::vk::Result::ERROR_OUT_OF_HOST_MEMORY | ash::vk::Result::ERROR_OUT_OF_DEVICE_MEMORY => Self::OutOfMemory,
            ash::vk::Result::ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT => Self::FullScreenExclusiveLost,
            _ => Self::Other,
        }
    }
}

impl std::fmt::Display for SwapchainError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for SwapchainError {}

#[derive(Clone, Copy)]
pub struct AcquiredImage {
    pub(crate) image: Image,
    pub(crate) image_index: usize,
    pub(crate) slot: usize,
    pub(crate) slot_count: usize,
    pub(crate) acquire_semaphore: ash::vk::Semaphore,
    pub(crate) present_semaphore: ash::vk::Semaphore,
    pub(crate) present_fence: ash::vk::Fence,

    pub(crate) present_state: *const std::sync::atomic::AtomicU8,
    pub(crate) suboptimal: bool,
}

impl AcquiredImage {
    #[inline]
    pub fn image(&self) -> Image {
        self.image
    }

    #[inline]
    pub fn frame_index(&self) -> usize {
        self.slot
    }

    #[inline]
    pub fn frame_slot(&self) -> usize {
        self.slot
    }

    #[inline]
    pub fn is_suboptimal(&self) -> bool {
        self.suboptimal
    }

    #[inline]
    pub fn frames_in_flight(&self) -> usize {
        self.slot_count
    }
}

pub struct Swapchain {
    pub(crate) inner: InnerSwapchain,
    pub(crate) surface: Surface,
}

impl Swapchain {
    pub fn resize(&mut self, width: u32, height: u32) {
        crate::wait_idle();

        let mut swapchain_description = self.inner.swapchain_description;
        swapchain_description.width = width;
        swapchain_description.height = height;

        let new = InnerSwapchain::new(&self.surface, &swapchain_description, Some(&self.inner), self.inner.ctx);

        self.inner.cleanup();
        self.inner = new;
    }

    pub fn extent(&self) -> (u32, u32) {
        (self.inner.extent.width, self.inner.extent.height)
    }

    pub fn format(&self) -> Format {
        self.inner.actual_format
    }

    pub fn present_mode(&self) -> PresentMode {
        self.inner.present_mode
    }

    pub fn acquire_image(&mut self) -> Result<AcquiredImage, SwapchainError> {
        self.inner.acquire_image()
    }

    pub fn frame_count(&self) -> usize {
        self.inner.slot_count
    }

    pub fn image_count(&self) -> usize {
        self.inner.actual_image_count
    }

    /// Present an acquired image using the queue recorded when the submit
    /// carrying [`crate::CommandBuffer::signal_present_on_submit`] executed.
    /// If no such submit has run for this image, returns
    /// [`SwapchainError::PresentNotSignaled`].
    pub fn present(&mut self, acquired_image: &AcquiredImage) -> Result<(), SwapchainError> {
        self.inner.present(acquired_image)
    }
}

impl Drop for Swapchain {
    fn drop(&mut self) {
        crate::wait_idle();
        self.inner.cleanup();
        self.surface.cleanup();
    }
}
