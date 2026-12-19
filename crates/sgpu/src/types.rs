use ash::vk;
use gpu_allocator::MemoryLocation;
use slotmap::DefaultKey;

use crate::commands::QueueType;

pub use sgpu_shaders::{BufferId, Read, SampledImageId, SamplerId, StorageImageId, TlasId, Usage, Write};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Extent3D {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
}

impl Extent3D {
    pub(crate) fn to_vk(self) -> ash::vk::Extent3D {
        ash::vk::Extent3D {
            width: self.width,
            height: self.height,
            depth: self.depth,
        }
    }
}

/// Wrapper for vk::Extent2D
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Extent2D {
    pub width: u32,
    pub height: u32,
}

impl Extent2D {
    pub(crate) fn to_vk(self) -> ash::vk::Extent2D {
        ash::vk::Extent2D {
            width: self.width,
            height: self.height,
        }
    }
}

/// Wrapper for vk::Offset3D
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Offset3D {
    pub x: i32,
    pub y: i32,
    pub z: i32,
}

impl Offset3D {
    pub(crate) fn to_vk(self) -> ash::vk::Offset3D {
        ash::vk::Offset3D {
            x: self.x,
            y: self.y,
            z: self.z,
        }
    }
}

/// Wrapper for vk::Offset2D
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Offset2D {
    pub x: i32,
    pub y: i32,
}

impl Offset2D {
    pub(crate) fn to_vk(self) -> ash::vk::Offset2D {
        ash::vk::Offset2D {
            x: self.x,
            y: self.y,
        }
    }
}

/// Memory Types
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemoryType {
    /// Resides on Gpu, Not accessible by the host
    DeviceLocal,
    /// Resides on Host, accessible by Gpu
    PreferHost,
    /// Resides on Gpu, accessible by Host
    HostVisible,
    /// Let driver choose
    Auto,
}

impl MemoryType {
    pub(crate) const fn to_vk(self) -> MemoryLocation {
        match self {
            Self::DeviceLocal => MemoryLocation::GpuOnly,
            Self::PreferHost => MemoryLocation::CpuToGpu,
            Self::HostVisible => MemoryLocation::GpuToCpu,
            Self::Auto => MemoryLocation::Unknown,
        }
    }
}

/// Memory requirements of a resource description
#[derive(Debug, Clone, Copy)]
pub struct ResourceRequirements {
    /// size in bytes.
    pub size: u64,
    /// Alignment in bytes
    pub alignment: u64,
    /// Raw vulkan memory bits
    pub memory_type_bits: u32,
}

/// One image member of a pooled heap
/// If the image shares memory with another image,
/// `aliased` must be true
pub struct PooledImageDescription {
    pub desc: ImageDescription,
    pub offset: u64,
    pub aliased: bool,
}

/// One buffer member of a pooled heap
pub struct PooledBufferDescription {
    pub desc: BufferDescription,
    pub offset: u64,
}

/// Resources pooled to share a simgle memory heap
pub struct PooledResourceDescription<'a> {
    pub images: &'a [PooledImageDescription],
    pub buffers: &'a [PooledBufferDescription],
}

bitflags::bitflags! {
    /// A wrapper struct for Vulkan's buffer usage flags.
    /// Can be combined using Bitwise Or (|)
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct BufferUsage: u32 {
        const STORAGE = vk::BufferUsageFlags::STORAGE_BUFFER.as_raw();
        const VERTEX = vk::BufferUsageFlags::VERTEX_BUFFER.as_raw();
        const INDEX = vk::BufferUsageFlags::INDEX_BUFFER.as_raw();
        const UNIFORM = vk::BufferUsageFlags::UNIFORM_BUFFER.as_raw();
        const INDIRECT = vk::BufferUsageFlags::INDIRECT_BUFFER.as_raw();
        const TRANSFER_SRC = vk::BufferUsageFlags::TRANSFER_SRC.as_raw();
        const TRANSFER_DST = vk::BufferUsageFlags::TRANSFER_DST.as_raw();
        const ACCELERATION_STRUCTURE_BUILD_INPUT = vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR.as_raw();
        const ACCELERATION_STRUCTURE_STORAGE = vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR.as_raw();
    }
}

impl BufferUsage {
    #[inline]
    pub const fn to_vk(self) -> vk::BufferUsageFlags {
        vk::BufferUsageFlags::from_raw(self.bits())
    }
}

/// Buffer descriptions, create mapped works only for perfer host memory type
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferDescription {
    pub usage: BufferUsage,
    pub size: vk::DeviceSize,
    pub memory_type: MemoryType,
}

impl Default for BufferDescription {
    fn default() -> Self {
        BufferDescription {
            usage: BufferUsage::STORAGE,
            size: 0,
            memory_type: MemoryType::DeviceLocal,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageType {
    Type1D,
    Type2D,
    Type3D,
}

impl ImageType {
    pub(crate) fn to_vk(self) -> vk::ImageType {
        match self {
            Self::Type1D => vk::ImageType::TYPE_1D,
            Self::Type2D => vk::ImageType::TYPE_2D,
            Self::Type3D => vk::ImageType::TYPE_3D,
        }
    }
}

bitflags::bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct ImageUsage: u32 {
        const TRANSFER_SRC = vk::ImageUsageFlags::TRANSFER_SRC.as_raw();
        const TRANSFER_DST = vk::ImageUsageFlags::TRANSFER_DST.as_raw();
        const SAMPLED = vk::ImageUsageFlags::SAMPLED.as_raw();
        const STORAGE = vk::ImageUsageFlags::STORAGE.as_raw();
        const COLOR_ATTACHMENT = vk::ImageUsageFlags::COLOR_ATTACHMENT.as_raw();
        const DEPTH_STENCIL_ATTACHMENT = vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT.as_raw();
    }
}

impl ImageUsage {
    #[inline]
    pub const fn to_vk(self) -> vk::ImageUsageFlags {
        vk::ImageUsageFlags::from_raw(self.bits())
    }

    #[inline]
    pub(crate) fn from_vk(flags: vk::ImageUsageFlags) -> Self {
        Self::from_bits_truncate(flags.as_raw())
    }
}

bitflags::bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct ImageCreateFlags: u32 {
        const NONE = 0;
        const CUBE_COMPATIBLE = vk::ImageCreateFlags::CUBE_COMPATIBLE.as_raw();
        const ARRAY_2D_COMPATIBLE = vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE.as_raw();
        const MUTABLE_FORMAT = vk::ImageCreateFlags::MUTABLE_FORMAT.as_raw();
        const ALIAS = vk::ImageCreateFlags::ALIAS.as_raw();
        const SPARSE_BINDING = vk::ImageCreateFlags::SPARSE_BINDING.as_raw();
        const SPARSE_RESIDENCY = vk::ImageCreateFlags::SPARSE_RESIDENCY.as_raw();
        const SPARSE_ALIASED = vk::ImageCreateFlags::SPARSE_ALIASED.as_raw();
        const BLOCK_TEXEL_VIEW_COMPATIBLE = vk::ImageCreateFlags::BLOCK_TEXEL_VIEW_COMPATIBLE.as_raw();
        const EXTENDED_USAGE = vk::ImageCreateFlags::EXTENDED_USAGE.as_raw();
        const PROTECTED = vk::ImageCreateFlags::PROTECTED.as_raw();
        const DISJOINT = vk::ImageCreateFlags::DISJOINT.as_raw();
        const CORNER_SAMPLED_NV = vk::ImageCreateFlags::CORNER_SAMPLED_NV.as_raw();
    }
}

impl ImageCreateFlags {
    #[inline]
    pub const fn to_vk(self) -> vk::ImageCreateFlags {
        vk::ImageCreateFlags::from_raw(self.bits())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Format {
    R8Unorm,
    R8Uint,
    R8Sint,
    Rg8Unorm,
    Rg8Uint,
    Rg8Sint,
    R16Unorm,
    R16Uint,
    R16Sint,
    R16Float,
    Rg16Float,
    Rgba16Unorm,
    Rgba16Uint,
    Rgba16Sint,
    Rgba8Unorm,
    Rgba8Srgb,
    Rgba8Snorm,
    Rgba8Uint,
    Rgba8Sint,
    Bgra8Unorm,
    Bgra8Srgb,
    Rgb565Unorm,
    Rgb10A2Unorm,
    Rg11B10Ufloat,
    R32Uint,
    R32Sint,
    Rg32Uint,
    Rg32Sint,
    Rg32Float,
    Rgb32Float,
    Rgba16Float,
    Rgba32Uint,
    Rgba32Sint,
    Rgba32Float,
    R32Float,
    D16Unorm,
    D24UnormS8Uint,
    D32Float,
    D32FloatS8Uint,
    BC1RgbaUnorm,
    BC1RgbaSrgb,
    BC3Unorm,
    BC3Srgb,
    BC4Unorm,
    BC5Unorm,
    BC6Huf16,
    BC7Unorm,
    BC7Srgb,
}

impl Format {
    #[inline]
    pub const fn to_vk(self) -> vk::Format {
        match self {
            Self::R8Unorm => vk::Format::R8_UNORM,
            Self::R8Uint => vk::Format::R8_UINT,
            Self::R8Sint => vk::Format::R8_SINT,
            Self::Rg8Unorm => vk::Format::R8G8_UNORM,
            Self::Rg8Uint => vk::Format::R8G8_UINT,
            Self::Rg8Sint => vk::Format::R8G8_SINT,
            Self::R16Unorm => vk::Format::R16_UNORM,
            Self::R16Uint => vk::Format::R16_UINT,
            Self::R16Sint => vk::Format::R16_SINT,
            Self::R16Float => vk::Format::R16_SFLOAT,
            Self::Rg16Float => vk::Format::R16G16_SFLOAT,
            Self::Rgba16Unorm => vk::Format::R16G16B16A16_UNORM,
            Self::Rgba16Uint => vk::Format::R16G16B16A16_UINT,
            Self::Rgba16Sint => vk::Format::R16G16B16A16_SINT,
            Self::Rgba8Unorm => vk::Format::R8G8B8A8_UNORM,
            Self::Rgba8Srgb => vk::Format::R8G8B8A8_SRGB,
            Self::Rgba8Snorm => vk::Format::R8G8B8A8_SNORM,
            Self::Rgba8Uint => vk::Format::R8G8B8A8_UINT,
            Self::Rgba8Sint => vk::Format::R8G8B8A8_SINT,
            Self::Bgra8Unorm => vk::Format::B8G8R8A8_UNORM,
            Self::Bgra8Srgb => vk::Format::B8G8R8A8_SRGB,
            Self::Rgb565Unorm => vk::Format::R5G6B5_UNORM_PACK16,
            Self::Rgb10A2Unorm => vk::Format::A2B10G10R10_UNORM_PACK32,
            Self::Rg11B10Ufloat => vk::Format::B10G11R11_UFLOAT_PACK32,
            Self::R32Uint => vk::Format::R32_UINT,
            Self::R32Sint => vk::Format::R32_SINT,
            Self::Rg32Uint => vk::Format::R32G32_UINT,
            Self::Rg32Sint => vk::Format::R32G32_SINT,
            Self::Rg32Float => vk::Format::R32G32_SFLOAT,
            Self::Rgb32Float => vk::Format::R32G32B32_SFLOAT,
            Self::Rgba16Float => vk::Format::R16G16B16A16_SFLOAT,
            Self::Rgba32Uint => vk::Format::R32G32B32A32_UINT,
            Self::Rgba32Sint => vk::Format::R32G32B32A32_SINT,
            Self::Rgba32Float => vk::Format::R32G32B32A32_SFLOAT,
            Self::R32Float => vk::Format::R32_SFLOAT,
            Self::D16Unorm => vk::Format::D16_UNORM,
            Self::D24UnormS8Uint => vk::Format::D24_UNORM_S8_UINT,
            Self::D32Float => vk::Format::D32_SFLOAT,
            Self::D32FloatS8Uint => vk::Format::D32_SFLOAT_S8_UINT,
            Self::BC1RgbaUnorm => vk::Format::BC1_RGBA_UNORM_BLOCK,
            Self::BC1RgbaSrgb => vk::Format::BC1_RGBA_SRGB_BLOCK,
            Self::BC3Unorm => vk::Format::BC3_UNORM_BLOCK,
            Self::BC3Srgb => vk::Format::BC3_SRGB_BLOCK,
            Self::BC4Unorm => vk::Format::BC4_UNORM_BLOCK,
            Self::BC5Unorm => vk::Format::BC5_UNORM_BLOCK,
            Self::BC6Huf16 => vk::Format::BC6H_UFLOAT_BLOCK,
            Self::BC7Unorm => vk::Format::BC7_UNORM_BLOCK,
            Self::BC7Srgb => vk::Format::BC7_SRGB_BLOCK,
        }
    }

    #[inline]
    pub const fn from_vk(format: vk::Format) -> Option<Self> {
        Some(match format {
            vk::Format::R8_UNORM => Self::R8Unorm,
            vk::Format::R8_UINT => Self::R8Uint,
            vk::Format::R8_SINT => Self::R8Sint,
            vk::Format::R8G8_UNORM => Self::Rg8Unorm,
            vk::Format::R8G8_UINT => Self::Rg8Uint,
            vk::Format::R8G8_SINT => Self::Rg8Sint,
            vk::Format::R16_UNORM => Self::R16Unorm,
            vk::Format::R16_UINT => Self::R16Uint,
            vk::Format::R16_SINT => Self::R16Sint,
            vk::Format::R16_SFLOAT => Self::R16Float,
            vk::Format::R16G16_SFLOAT => Self::Rg16Float,
            vk::Format::R16G16B16A16_UNORM => Self::Rgba16Unorm,
            vk::Format::R16G16B16A16_UINT => Self::Rgba16Uint,
            vk::Format::R16G16B16A16_SINT => Self::Rgba16Sint,
            vk::Format::R8G8B8A8_UNORM => Self::Rgba8Unorm,
            vk::Format::R8G8B8A8_SRGB => Self::Rgba8Srgb,
            vk::Format::R8G8B8A8_SNORM => Self::Rgba8Snorm,
            vk::Format::R8G8B8A8_UINT => Self::Rgba8Uint,
            vk::Format::R8G8B8A8_SINT => Self::Rgba8Sint,
            vk::Format::B8G8R8A8_UNORM => Self::Bgra8Unorm,
            vk::Format::B8G8R8A8_SRGB => Self::Bgra8Srgb,
            vk::Format::R5G6B5_UNORM_PACK16 => Self::Rgb565Unorm,
            vk::Format::A2B10G10R10_UNORM_PACK32 => Self::Rgb10A2Unorm,
            vk::Format::B10G11R11_UFLOAT_PACK32 => Self::Rg11B10Ufloat,
            vk::Format::R32_UINT => Self::R32Uint,
            vk::Format::R32_SINT => Self::R32Sint,
            vk::Format::R32G32_UINT => Self::Rg32Uint,
            vk::Format::R32G32_SINT => Self::Rg32Sint,
            vk::Format::R32G32_SFLOAT => Self::Rg32Float,
            vk::Format::R32G32B32_SFLOAT => Self::Rgb32Float,
            vk::Format::R16G16B16A16_SFLOAT => Self::Rgba16Float,
            vk::Format::R32G32B32A32_UINT => Self::Rgba32Uint,
            vk::Format::R32G32B32A32_SINT => Self::Rgba32Sint,
            vk::Format::R32G32B32A32_SFLOAT => Self::Rgba32Float,
            vk::Format::R32_SFLOAT => Self::R32Float,
            vk::Format::D16_UNORM => Self::D16Unorm,
            vk::Format::D24_UNORM_S8_UINT => Self::D24UnormS8Uint,
            vk::Format::D32_SFLOAT => Self::D32Float,
            vk::Format::D32_SFLOAT_S8_UINT => Self::D32FloatS8Uint,
            vk::Format::BC1_RGBA_UNORM_BLOCK => Self::BC1RgbaUnorm,
            vk::Format::BC1_RGBA_SRGB_BLOCK => Self::BC1RgbaSrgb,
            vk::Format::BC3_UNORM_BLOCK => Self::BC3Unorm,
            vk::Format::BC3_SRGB_BLOCK => Self::BC3Srgb,
            vk::Format::BC4_UNORM_BLOCK => Self::BC4Unorm,
            vk::Format::BC5_UNORM_BLOCK => Self::BC5Unorm,
            vk::Format::BC6H_UFLOAT_BLOCK => Self::BC6Huf16,
            vk::Format::BC7_UNORM_BLOCK => Self::BC7Unorm,
            vk::Format::BC7_SRGB_BLOCK => Self::BC7Srgb,
            _ => return None,
        })
    }

    pub const fn is_srgb(self) -> bool {
        matches!(self, Self::Rgba8Srgb | Self::Bgra8Srgb | Self::BC1RgbaSrgb | Self::BC3Srgb | Self::BC7Srgb)
    }

    pub const fn is_depth_stencil(self) -> bool {
        matches!(self, Self::D16Unorm | Self::D24UnormS8Uint | Self::D32Float | Self::D32FloatS8Uint)
    }
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SampleCount {
    Type1,
    Type2,
    Type4,
    Type8,
    Type16,
    Type32,
    Type64,
}

impl SampleCount {
    pub(crate) const fn to_vk(self) -> vk::SampleCountFlags {
        match self {
            Self::Type1 => vk::SampleCountFlags::TYPE_1,
            Self::Type2 => vk::SampleCountFlags::TYPE_2,
            Self::Type4 => vk::SampleCountFlags::TYPE_4,
            Self::Type8 => vk::SampleCountFlags::TYPE_8,
            Self::Type16 => vk::SampleCountFlags::TYPE_16,
            Self::Type32 => vk::SampleCountFlags::TYPE_32,
            Self::Type64 => vk::SampleCountFlags::TYPE_64,
        }
    }
}

#[derive(Copy, Clone, PartialEq, Eq)]
pub struct ImageDescription {
    pub create_flags: ImageCreateFlags,
    pub usage: ImageUsage,
    pub format: Format,
    pub image_type: ImageType,
    pub extent: Extent3D,
    pub memory_type: MemoryType,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub samples: SampleCount,
    pub default_view: ImageViewDescription,
}

impl Default for ImageDescription {
    fn default() -> Self {
        Self {
            create_flags: ImageCreateFlags::NONE,
            usage: ImageUsage::SAMPLED,
            format: Format::Rgba16Float,
            image_type: ImageType::Type2D,
            extent: Extent3D {
                width: 1,
                height: 1,
                depth: 1,
            },
            memory_type: MemoryType::Auto,
            mip_levels: 1,
            array_layers: 1,
            samples: SampleCount::Type1,
            default_view: ImageViewDescription::default(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ImageSubresources {
    pub aspect: ImageAspect,
    pub mip_level: u32,
    pub base_array_layer: u32,
    pub layer_count: u32,

    // this only matters for Subresource range
    pub level_count: u32,
}

impl ImageSubresources {
    /// This range with `AUTO` resolved against `format`.
    pub(crate) fn resolved_for(self, format: vk::Format) -> Self {
        ImageSubresources {
            aspect: self.aspect.resolved_for(format),
            ..self
        }
    }

    pub(crate) const fn to_vk_subresource_layers(self) -> vk::ImageSubresourceLayers {
        vk::ImageSubresourceLayers {
            aspect_mask: self.aspect.to_vk(),
            mip_level: self.mip_level,
            base_array_layer: self.base_array_layer,
            layer_count: self.layer_count,
        }
    }

    pub(crate) const fn to_vk_subresource_range(self) -> vk::ImageSubresourceRange {
        vk::ImageSubresourceRange {
            aspect_mask: self.aspect.to_vk(),
            base_mip_level: self.mip_level,
            level_count: self.level_count,
            base_array_layer: self.base_array_layer,
            layer_count: self.layer_count,
        }
    }
}

impl Default for ImageSubresources {
    fn default() -> Self {
        ImageSubresources {
            aspect: ImageAspect::AUTO,
            mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        }
    }
}

// Image View Description
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub enum ImageViewType {
    Type1D,
    Type2D,
    Type3D,
    Cube,
    Type1DArray,
    Type2DArray,
    CubeArray,
}

impl ImageViewType {
    pub(crate) const fn to_vk(self) -> vk::ImageViewType {
        match self {
            Self::Type1D => vk::ImageViewType::TYPE_1D,
            Self::Type2D => vk::ImageViewType::TYPE_2D,
            Self::Type3D => vk::ImageViewType::TYPE_3D,
            Self::Cube => vk::ImageViewType::CUBE,
            Self::Type1DArray => vk::ImageViewType::TYPE_1D_ARRAY,
            Self::Type2DArray => vk::ImageViewType::TYPE_2D_ARRAY,
            Self::CubeArray => vk::ImageViewType::CUBE_ARRAY,
        }
    }
}

bitflags::bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct ImageAspect: u32 {
        const COLOR = vk::ImageAspectFlags::COLOR.as_raw();
        const DEPTH = vk::ImageAspectFlags::DEPTH.as_raw();
        const STENCIL = vk::ImageAspectFlags::STENCIL.as_raw();
        const AUTO = 1 << 31;
    }
}

impl ImageAspect {
    pub(crate) fn resolved_for(self, format: vk::Format) -> Self {
        if self != Self::AUTO {
            return self;
        }
        match format {
            vk::Format::D16_UNORM | vk::Format::X8_D24_UNORM_PACK32 | vk::Format::D32_SFLOAT => Self::DEPTH,
            vk::Format::D24_UNORM_S8_UINT | vk::Format::D32_SFLOAT_S8_UINT => Self::DEPTH | Self::STENCIL,
            _ => Self::COLOR,
        }
    }

    #[inline]
    pub const fn to_vk(self) -> vk::ImageAspectFlags {
        assert!(!self.contains(Self::AUTO), "ImageAspect::AUTO must be resolved against an image format before use");
        vk::ImageAspectFlags::from_raw(self.bits())
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct ImageViewDescription {
    pub view_type: ImageViewType,
    pub subresources: ImageSubresources,
}

impl Default for ImageViewDescription {
    fn default() -> Self {
        Self {
            view_type: ImageViewType::Type2D,
            subresources: ImageSubresources::default(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterMode {
    Nearest,
    Linear,
}

impl FilterMode {
    pub(crate) const fn to_vk(self) -> vk::Filter {
        match self {
            Self::Nearest => vk::Filter::NEAREST,
            Self::Linear => vk::Filter::LINEAR,
        }
    }

    pub(crate) const fn to_vk_mipmap(self) -> vk::SamplerMipmapMode {
        match self {
            Self::Nearest => vk::SamplerMipmapMode::NEAREST,
            Self::Linear => vk::SamplerMipmapMode::LINEAR,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SamplerAddressMode {
    Repeat,
    MirroredRepeat,
    ClampToEdge,
    ClampToBorder,
}

impl SamplerAddressMode {
    pub(crate) const fn to_vk(self) -> vk::SamplerAddressMode {
        match self {
            Self::Repeat => vk::SamplerAddressMode::REPEAT,
            Self::MirroredRepeat => vk::SamplerAddressMode::MIRRORED_REPEAT,
            Self::ClampToEdge => vk::SamplerAddressMode::CLAMP_TO_EDGE,
            Self::ClampToBorder => vk::SamplerAddressMode::CLAMP_TO_BORDER,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplerDescription {
    pub filter: FilterMode,
    pub mipmap_mode: FilterMode,
    pub address_mode_u: SamplerAddressMode,
    pub address_mode_v: SamplerAddressMode,
    pub address_mode_w: SamplerAddressMode,
    pub lod_min: f32,
    pub lod_max: f32,
}

impl Default for SamplerDescription {
    fn default() -> Self {
        Self {
            filter: FilterMode::Linear,
            mipmap_mode: FilterMode::Linear,
            address_mode_u: SamplerAddressMode::Repeat,
            address_mode_v: SamplerAddressMode::Repeat,
            address_mode_w: SamplerAddressMode::Repeat,
            lod_min: 0.0,
            lod_max: 16.0,
        }
    }
}

/// A vulkan Buffer
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Buffer {
    pub(crate) raw: vk::Buffer,
    pub(crate) id: DefaultKey,
    pub(crate) device_address: u64,
    pub(crate) size: u64,
    pub(crate) descriptor_index: u32,
}

impl Default for Buffer {
    fn default() -> Self {
        Self {
            raw: vk::Buffer::null(),
            id: DefaultKey::default(),
            device_address: 0,
            size: 0,
            descriptor_index: u32::MAX,
        }
    }
}

impl Buffer {
    pub fn descriptor_index<U: Usage>(&self) -> BufferId<U> {
        BufferId::new(self.descriptor_index)
    }
}

/// A vulkan Sampler, bound into the bindless sampler array on creation
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Sampler {
    pub(crate) raw: vk::Sampler,
    pub(crate) id: DefaultKey,
    pub(crate) descriptor_index: u32,
}

impl Default for Sampler {
    fn default() -> Self {
        Self {
            raw: vk::Sampler::null(),
            id: DefaultKey::default(),
            descriptor_index: u32::MAX,
        }
    }
}

impl Sampler {
    pub fn descriptor_index(&self) -> SamplerId {
        SamplerId::new(self.descriptor_index)
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct Image {
    pub(crate) raw: vk::Image,
    pub(crate) default_view: ImageView,
    pub(crate) id: DefaultKey,
    pub(crate) format: vk::Format,
}

impl Image {
    pub fn create_view(&self, image_view_desc: &ImageViewDescription) -> ImageView {
        let ctx = crate::CONTEXT.get().unwrap();
        ctx.create_image_view(image_view_desc, *self)
    }

    pub fn create_view_with_usage(&self, image_view_desc: &ImageViewDescription, usage: ImageUsage) -> ImageView {
        let ctx = crate::CONTEXT.get().unwrap();
        ctx.create_image_view_with_usage(image_view_desc, *self, usage)
    }

    pub fn default_view(&self) -> ImageView {
        self.default_view
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct ImageView {
    pub(crate) raw: vk::ImageView,
    pub(crate) id: DefaultKey,
    pub(crate) sampled_index: u32,
    pub(crate) storage_index: u32,
}

impl Default for ImageView {
    fn default() -> Self {
        Self {
            raw: vk::ImageView::null(),
            id: DefaultKey::default(),
            sampled_index: u32::MAX,
            storage_index: u32::MAX,
        }
    }
}

impl ImageView {
    pub fn sampled_id(&self) -> SampledImageId {
        SampledImageId::new(self.sampled_index)
    }

    pub fn storage_id<U: Usage>(&self) -> StorageImageId<U> {
        StorageImageId::new(self.storage_index)
    }
}

/// A region for buffer-to-image or image-to-buffer copy operations.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct BufferImageCopyRegion {
    pub buffer_offset: u64,
    pub buffer_row_length: u32,
    pub buffer_image_height: u32,
    pub image_subresource: ImageSubresources,
    pub image_offset: Offset3D,
    pub image_extent: Extent3D,
}

impl BufferImageCopyRegion {
    pub(crate) fn to_vk(self, format: vk::Format) -> vk::BufferImageCopy {
        vk::BufferImageCopy {
            buffer_offset: self.buffer_offset,
            buffer_row_length: self.buffer_row_length,
            buffer_image_height: self.buffer_image_height,
            image_subresource: self.image_subresource.resolved_for(format).to_vk_subresource_layers(),
            image_offset: self.image_offset.to_vk(),
            image_extent: self.image_extent.to_vk(),
        }
    }
}

/// A region for image-to-image copy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImageCopyRegion {
    pub src_subresource: ImageSubresources,
    pub src_offset: Offset3D,
    pub dst_subresource: ImageSubresources,
    pub dst_offset: Offset3D,
    pub extent: Extent3D,
}

impl ImageCopyRegion {
    pub(crate) fn to_vk(self, src_format: vk::Format, dst_format: vk::Format) -> vk::ImageCopy {
        vk::ImageCopy {
            src_subresource: self.src_subresource.resolved_for(src_format).to_vk_subresource_layers(),
            src_offset: self.src_offset.to_vk(),
            dst_subresource: self.dst_subresource.resolved_for(dst_format).to_vk_subresource_layers(),
            dst_offset: self.dst_offset.to_vk(),
            extent: self.extent.to_vk(),
        }
    }
}

/// A region for blit operations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlitRegion {
    pub src_subresource: ImageSubresources,
    pub src_offsets: [Offset3D; 2],
    pub dst_subresource: ImageSubresources,
    pub dst_offsets: [Offset3D; 2],
}

impl BlitRegion {
    pub(crate) fn to_vk(self, src_format: vk::Format, dst_format: vk::Format) -> vk::ImageBlit {
        vk::ImageBlit {
            src_subresource: self.src_subresource.resolved_for(src_format).to_vk_subresource_layers(),
            src_offsets: [
                self.src_offsets[0].to_vk(),
                self.src_offsets[1].to_vk(),
            ],
            dst_subresource: self.dst_subresource.resolved_for(dst_format).to_vk_subresource_layers(),
            dst_offsets: [
                self.dst_offsets[0].to_vk(),
                self.dst_offsets[1].to_vk(),
            ],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Filter {
    Nearest,
    Linear,
}

impl Filter {
    pub(crate) fn to_vk(self) -> vk::Filter {
        match self {
            Self::Nearest => vk::Filter::NEAREST,
            Self::Linear => vk::Filter::LINEAR,
        }
    }
}

/// Used for sync. Every submit returns a counter
/// Other command buffers can wait on a counter.
/// u8 queue + u56 counter
#[derive(Clone, Copy)]
pub struct Counter {
    data: u64,
}

impl Counter {
    const VALUE_MASK: u64 = (1u64 << 56) - 1;

    pub(crate) fn encode(queue: QueueType, value: u64) -> Counter {
        let q = (queue as u64) << 56;
        Counter {
            data: q | (value & Self::VALUE_MASK),
        }
    }

    pub(crate) fn decode(&self) -> (QueueType, u64) {
        let queue_raw = (self.data >> 56) as usize;
        let value = self.data & Self::VALUE_MASK;

        let queue = QueueType::QUEUE_TYPES[queue_raw];
        (queue, value)
    }
}

bitflags::bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct AccelerationStructureFlags: u32 {
        const PREFER_FAST_TRACE = vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE.as_raw();
        const PREFER_FAST_BUILD = vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD.as_raw();
        const ALLOW_UPDATE      = vk::BuildAccelerationStructureFlagsKHR::ALLOW_UPDATE.as_raw();
        const ALLOW_COMPACTION  = vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION.as_raw();
        const LOW_MEMORY        = vk::BuildAccelerationStructureFlagsKHR::LOW_MEMORY.as_raw();
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct GeometryFlags: u32 {
        const OPAQUE                          = vk::GeometryFlagsKHR::OPAQUE.as_raw();
        const NO_DUPLICATE_ANY_HIT_INVOCATION = vk::GeometryFlagsKHR::NO_DUPLICATE_ANY_HIT_INVOCATION.as_raw();
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct InstanceFlags: u8 {
        const TRIANGLE_FACING_CULL_DISABLE = vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE.as_raw() as u8;
        const TRIANGLE_FLIP_FACING         = vk::GeometryInstanceFlagsKHR::TRIANGLE_FLIP_FACING.as_raw() as u8;
        const FORCE_OPAQUE                 = vk::GeometryInstanceFlagsKHR::FORCE_OPAQUE.as_raw() as u8;
        const FORCE_NO_OPAQUE              = vk::GeometryInstanceFlagsKHR::FORCE_NO_OPAQUE.as_raw() as u8;
    }
}

impl AccelerationStructureFlags {
    #[inline]
    pub(crate) const fn to_vk(self) -> vk::BuildAccelerationStructureFlagsKHR {
        vk::BuildAccelerationStructureFlagsKHR::from_raw(self.bits())
    }
}

impl GeometryFlags {
    #[inline]
    pub(crate) const fn to_vk(self) -> vk::GeometryFlagsKHR {
        vk::GeometryFlagsKHR::from_raw(self.bits())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexType {
    Uint16,
    Uint32,
}

impl IndexType {
    #[inline]
    pub(crate) const fn to_vk(self) -> vk::IndexType {
        match self {
            Self::Uint16 => vk::IndexType::UINT16,
            Self::Uint32 => vk::IndexType::UINT32,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlasBuild {
    Build(Blas),
    Update {
        src: Blas,
        dst: Blas,
    },
}

impl BlasBuild {
    pub(crate) const fn dst(self) -> Blas {
        match self {
            Self::Build(blas) => blas,
            Self::Update { dst, .. } => dst,
        }
    }

    pub(crate) const fn src(self) -> Option<Blas> {
        match self {
            Self::Build(_) => None,
            Self::Update { src, .. } => Some(src),
        }
    }

    #[inline]
    pub(crate) const fn to_vk(self) -> vk::BuildAccelerationStructureModeKHR {
        match self {
            Self::Build(_) => vk::BuildAccelerationStructureModeKHR::BUILD,
            Self::Update { .. } => vk::BuildAccelerationStructureModeKHR::UPDATE,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TlasBuild {
    Build(Tlas),
    Update {
        src: Tlas,
        dst: Tlas,
    },
}

impl TlasBuild {
    pub(crate) const fn dst(self) -> Tlas {
        match self {
            Self::Build(tlas) => tlas,
            Self::Update { dst, .. } => dst,
        }
    }

    pub(crate) const fn src(self) -> Option<Tlas> {
        match self {
            Self::Build(_) => None,
            Self::Update { src, .. } => Some(src),
        }
    }

    #[inline]
    pub(crate) const fn to_vk(self) -> vk::BuildAccelerationStructureModeKHR {
        match self {
            Self::Build(_) => vk::BuildAccelerationStructureModeKHR::BUILD,
            Self::Update { .. } => vk::BuildAccelerationStructureModeKHR::UPDATE,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Blas {
    pub(crate) raw: vk::AccelerationStructureKHR,
    pub(crate) device_address: u64,
    pub(crate) id: DefaultKey,
}

impl Blas {
    pub fn device_address(&self) -> u64 {
        self.device_address
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tlas {
    pub(crate) raw: vk::AccelerationStructureKHR,
    pub(crate) device_address: u64,
    pub(crate) id: DefaultKey,
    pub(crate) descriptor_index: u32,
}

impl Default for Tlas {
    fn default() -> Self {
        Self {
            raw: vk::AccelerationStructureKHR::null(),
            device_address: 0,
            id: DefaultKey::default(),
            descriptor_index: u32::MAX,
        }
    }
}

impl Tlas {
    pub fn device_address(&self) -> u64 {
        self.device_address
    }

    pub fn descriptor_index(&self) -> TlasId {
        TlasId::new(self.descriptor_index)
    }
}

// updates to use the enums provided above.
#[derive(Clone, Copy)]
pub enum BlasGeometry {
    Triangles {
        vertex_buffer: Buffer,
        vertex_buffer_offset: u64,
        vertex_format: Format,
        vertex_stride: u32,
        vertex_count: u32,
        index_buffer: Option<(Buffer, u64)>,
        index_type: IndexType,
        primitive_count: u32,
        transform: Option<(Buffer, u64)>,
        flags: GeometryFlags,
    },
    Aabbs {
        buffer: Buffer,
        buffer_offset: u64,
        stride: u32,
        primitive_count: u32,
        flags: GeometryFlags,
    },
}

impl BlasGeometry {
    pub(crate) fn to_type(&self) -> BlasGeometryType {
        match *self {
            Self::Aabbs {
                stride,
                primitive_count,
                flags,
                ..
            } => BlasGeometryType::Aabbs {
                stride,
                primitive_count,
                flags,
            },
            Self::Triangles {
                vertex_format,
                vertex_stride,
                vertex_count,
                index_type,
                primitive_count,
                flags,
                ..
            } => BlasGeometryType::Triangles {
                vertex_format,
                vertex_stride,
                max_vertex: vertex_count.saturating_sub(1),
                index_type,
                primitive_count,
                flags,
            },
        }
    }
}

#[derive(Clone, Copy)]
pub struct BlasDescription<'a> {
    pub geometries: &'a [BlasGeometry],
    pub flags: AccelerationStructureFlags,
    /// Buffer where BLAS is stored
    pub buffer: Buffer,
    /// Byte offset of that region inside buffer.
    pub offset: u64,
}

impl<'a> Default for BlasDescription<'a> {
    fn default() -> Self {
        Self {
            geometries: &[],
            flags: AccelerationStructureFlags::PREFER_FAST_TRACE,
            buffer: Buffer::default(),
            offset: 0,
        }
    }
}

pub const BLAS_INSTANCE_SIZE: u64 = 64;

/// One instance of Blas in Tlas
#[derive(Clone, Copy, PartialEq)]
pub struct BlasInstance {
    pub transform: [f32; 12],
    pub custom_index: u32,
    pub mask: u8,
    pub sbt_offset: u32,
    pub flags: InstanceFlags,
    pub blas: Blas,
}

impl BlasInstance {
    pub fn new(blas: Blas) -> Self {
        Self {
            transform: [
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
            ],
            custom_index: 0,
            mask: 0xFF,
            sbt_offset: 0,
            flags: InstanceFlags::empty(),
            blas,
        }
    }

    /// Get the exact vulkan struct for BlasInstance. This must be copied into the instance buffer
    pub fn bytes(&self) -> [u8; 64] {
        let mut out = [0; 64];
        for (i, value) in self.transform.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&value.to_ne_bytes());
        }

        out[48..52].copy_from_slice(&((self.custom_index & 0x00FF_FFFF) | ((self.mask as u32) << 24)).to_ne_bytes());
        out[52..56].copy_from_slice(&((self.sbt_offset & 0x00FF_FFFF) | ((self.flags.bits() as u32) << 24)).to_ne_bytes());
        out[56..64].copy_from_slice(&self.blas.device_address().to_ne_bytes());

        out
    }
}

#[derive(Clone, Copy)]
pub struct TlasDescription {
    /// The number instances the TLAS can support
    pub max_instances: u32,
    pub flags: AccelerationStructureFlags,
    /// Buffer where TLAS is stored
    pub buffer: Buffer,
    /// Byte offset of that region inside buffer.
    pub offset: u64,
}

impl Default for TlasDescription {
    fn default() -> Self {
        Self {
            max_instances: 0,
            flags: AccelerationStructureFlags::PREFER_FAST_TRACE,
            buffer: Buffer::default(),
            offset: 0,
        }
    }
}

pub enum BlasGeometryType {
    Aabbs {
        stride: u32,
        primitive_count: u32,
        flags: GeometryFlags,
    },
    Triangles {
        vertex_format: Format,
        vertex_stride: u32,
        max_vertex: u32,
        index_type: IndexType,
        primitive_count: u32,
        flags: GeometryFlags,
    },
}

pub struct BlasBuildSizesDescription<'a> {
    pub geometries: &'a [BlasGeometryType],
    pub flags: AccelerationStructureFlags,
}

pub struct TlasBuildSizesDescription {
    pub max_instances: u32,
    pub flags: AccelerationStructureFlags,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AccelerationStructureBuildSizes {
    pub as_size: u64,
    pub scratch_size: u64,
    pub update_scratch_size: u64,
}

impl AccelerationStructureBuildSizes {
    pub(crate) fn from_vk(sizes: vk::AccelerationStructureBuildSizesInfoKHR, scratch_alignment: u64) -> Self {
        Self {
            as_size: sizes.acceleration_structure_size,
            scratch_size: if sizes.build_scratch_size > 0 {
                sizes.build_scratch_size + scratch_alignment - 1
            } else {
                0
            },
            update_scratch_size: if sizes.update_scratch_size > 0 {
                sizes.update_scratch_size + scratch_alignment - 1
            } else {
                0
            },
        }
    }
}

// to vk implementations for stuff

pub(crate) struct BlasGeometryVk<'a> {
    pub(crate) geometries: Vec<vk::AccelerationStructureGeometryKHR<'a>>,
    pub(crate) ranges: Vec<vk::AccelerationStructureBuildRangeInfoKHR>,
}

pub(crate) fn blas_geometry_vk(geometries: &[BlasGeometry]) -> BlasGeometryVk<'_> {
    let mut geometries_vk = Vec::with_capacity(geometries.len());
    let mut ranges = Vec::with_capacity(geometries.len());
    let mut primitive_counts = Vec::with_capacity(geometries.len());

    for geometry in geometries {
        let (geometry_vk, range, primitive_count) = match *geometry {
            BlasGeometry::Triangles {
                vertex_buffer,
                vertex_buffer_offset,
                vertex_format,
                vertex_stride,
                vertex_count,
                index_buffer,
                index_type,
                primitive_count,
                transform,
                flags,
            } => {
                let triangles = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
                    .vertex_format(vertex_format.to_vk())
                    .vertex_data(vk::DeviceOrHostAddressConstKHR {
                        device_address: vertex_buffer.device_address + vertex_buffer_offset,
                    })
                    .vertex_stride(vertex_stride as u64)
                    .max_vertex(vertex_count.saturating_sub(1))
                    .index_type(index_type.to_vk())
                    .index_data(
                        index_buffer
                            .map(|buffer| vk::DeviceOrHostAddressConstKHR {
                                device_address: buffer.0.device_address + buffer.1,
                            })
                            .unwrap_or_default(),
                    )
                    .transform_data(match transform {
                        Some((buffer, offset)) => vk::DeviceOrHostAddressConstKHR {
                            device_address: buffer.device_address + offset,
                        },
                        None => vk::DeviceOrHostAddressConstKHR::default(),
                    });

                let geometry = vk::AccelerationStructureGeometryKHR::default().geometry_type(vk::GeometryTypeKHR::TRIANGLES).geometry(vk::AccelerationStructureGeometryDataKHR { triangles }).flags(flags.to_vk());

                (geometry, vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(primitive_count), primitive_count)
            }
            BlasGeometry::Aabbs {
                buffer,
                buffer_offset,
                stride,
                primitive_count,
                flags,
            } => {
                let aabbs = vk::AccelerationStructureGeometryAabbsDataKHR::default()
                    .data(vk::DeviceOrHostAddressConstKHR {
                        device_address: buffer.device_address + buffer_offset,
                    })
                    .stride(stride as u64);

                let geometry = vk::AccelerationStructureGeometryKHR::default().geometry_type(vk::GeometryTypeKHR::AABBS).geometry(vk::AccelerationStructureGeometryDataKHR { aabbs }).flags(flags.to_vk());

                (geometry, vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(primitive_count), primitive_count)
            }
        };

        geometries_vk.push(geometry_vk);
        ranges.push(range);
        primitive_counts.push(primitive_count);
    }

    BlasGeometryVk {
        geometries: geometries_vk,
        ranges,
    }
}

impl<'a> BlasBuildSizesDescription<'a> {
    pub(crate) fn to_vk(&'a self) -> (Vec<vk::AccelerationStructureGeometryKHR<'a>>, Vec<u32>) {
        let geometries: Vec<vk::AccelerationStructureGeometryKHR> = self
            .geometries
            .iter()
            .map(|geometry| match *geometry {
                BlasGeometryType::Aabbs {
                    stride,
                    flags,
                    ..
                } => {
                    let aabbs = vk::AccelerationStructureGeometryAabbsDataKHR::default().stride(stride as u64);

                    vk::AccelerationStructureGeometryKHR::default().geometry_type(vk::GeometryTypeKHR::AABBS).geometry(vk::AccelerationStructureGeometryDataKHR { aabbs }).flags(flags.to_vk())
                }

                BlasGeometryType::Triangles {
                    vertex_format,
                    vertex_stride,
                    max_vertex,
                    index_type,
                    flags,
                    ..
                } => {
                    let triangles = vk::AccelerationStructureGeometryTrianglesDataKHR::default().vertex_format(vertex_format.to_vk()).vertex_stride(vertex_stride as u64).max_vertex(max_vertex).index_type(index_type.to_vk());

                    vk::AccelerationStructureGeometryKHR::default().geometry_type(vk::GeometryTypeKHR::TRIANGLES).geometry(vk::AccelerationStructureGeometryDataKHR { triangles }).flags(flags.to_vk())
                }
            })
            .collect();

        let primitive_counts: Vec<u32> = self
            .geometries
            .iter()
            .map(|geometry| match geometry {
                BlasGeometryType::Aabbs {
                    primitive_count,
                    ..
                }
                | BlasGeometryType::Triangles {
                    primitive_count,
                    ..
                } => *primitive_count,
            })
            .collect();

        (geometries, primitive_counts)
    }
}
