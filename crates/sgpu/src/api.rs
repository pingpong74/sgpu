use crate::{
    ComputePipeline, SgpuError,
    backend::{Context, InnerSwapchain, Surface},
    commands::{CommandBuffer, QueueType},
    pipeline::{RasterizationPipeline, RasterizationPipelineDescription, ShaderModule},
    query::QueryPool,
    swapchain::{Swapchain, SwapchainDescription},
    types::*,
};

use raw_window_handle::{HasDisplayHandle, HasWindowHandle};

pub struct SgpuInititizationInfo {
    pub app_name: &'static str,
    pub enable_validation_layers: bool,
    pub enable_sync_validation: bool,
    pub window_handle: Option<raw_window_handle::RawWindowHandle>,

    pub mesh_shaders: bool,
    pub atomic_float_operations: bool,
    pub ray_tracing: bool,
    pub enable_pipeline_cache: bool,
}

impl SgpuInititizationInfo {
    pub fn default_from_window<W: HasWindowHandle>(window: &W) -> SgpuInititizationInfo {
        SgpuInititizationInfo {
            window_handle: Some(window.window_handle().unwrap().as_raw()),
            ..Default::default()
        }
    }
}

impl Default for SgpuInititizationInfo {
    fn default() -> Self {
        Self {
            app_name: "Default",
            enable_validation_layers: false,
            enable_sync_validation: false,
            window_handle: None,
            mesh_shaders: false,
            atomic_float_operations: false,
            ray_tracing: false,
            enable_pipeline_cache: false,
        }
    }
}

impl SgpuInititizationInfo {
    pub fn with_pipeline_cache(mut self, enable: bool) -> Self {
        self.enable_pipeline_cache = enable;
        self
    }
}

/// Main function, needs to be called before everythign else
pub fn sgpu_init(init_info: &SgpuInititizationInfo) -> Result<(), SgpuError> {
    crate::CONTEXT.set(Context::new(init_info)).map_err(|_| SgpuError::invalid("sgpu is already initialized"))
}

/// Serialized pipeline-cache bytes for the current device, or `None` when the
/// pipeline cache is disabled (see [`SgpuInititizationInfo::enable_pipeline_cache`]).
pub fn pipeline_cache_data() -> Option<Vec<u8>> {
    crate::CONTEXT.get().and_then(|ctx| ctx.pipeline_cache_data())
}

/// Merge serialized pipeline-cache bytes produced by a previous run. Returns
/// an error when the pipeline cache is disabled or Vulkan rejects the data.
pub fn merge_pipeline_cache_data(data: &[u8]) -> Result<(), SgpuError> {
    let ctx = crate::CONTEXT.get().ok_or(SgpuError::NotInitialized)?;
    Ok(ctx.merge_pipeline_cache_data(data)?)
}

pub fn create_buffer(buffer_desc: &BufferDescription) -> Buffer {
    crate::CONTEXT.get().expect("Not initialized").create_buffer(buffer_desc)
}

pub fn buffer_as_slice<T>(buffer: &Buffer) -> &[T] {
    crate::CONTEXT.get().expect("Not initialized").as_slice(buffer)
}

pub fn buffer_as_slice_mut<T>(buffer: &Buffer) -> &mut [T] {
    crate::CONTEXT.get().expect("Not initialized").as_mut_slice(buffer)
}

/// Destroy a buffer immediately. The GPU must not still be using it; record
/// [`CommandBuffer::destroy_buffer`] instead to defer destruction until a
/// submission completes.
pub fn destroy_buffer(buffer: Buffer) {
    crate::CONTEXT.get().expect("Not initialized").destroy_buffer(buffer);
}

pub fn create_image(image_desc: &ImageDescription) -> Image {
    crate::CONTEXT.get().expect("Not initialized").create_image(image_desc)
}

pub fn image_requirements(image_desc: &ImageDescription, aliased: bool) -> ResourceRequirements {
    crate::CONTEXT.get().expect("Not initialized").image_requirements(image_desc, aliased)
}

pub fn buffer_requirements(buffer_desc: &BufferDescription) -> ResourceRequirements {
    crate::CONTEXT.get().expect("Not initialized").buffer_requirements(buffer_desc)
}

/// Creates one aliased heap of resources
///
/// # Safety
/// Images must carry `aliased: true` when they are aliased
pub unsafe fn create_pooled_resources(plan: &PooledResourceDescription<'_>) -> (Vec<Image>, Vec<Buffer>) {
    crate::CONTEXT.get().expect("Not initialized").create_pooled_resources(plan)
}

/// Destroy an image and its default view immediately. The GPU must not still
/// be using it; record [`CommandBuffer::destroy_image`] instead to defer
/// destruction until a submission completes.
pub fn destroy_image(image: Image) {
    crate::CONTEXT.get().expect("Not initialized").destroy_image(image);
}

/// Destroy an image view immediately. The GPU must not still be using it;
/// record [`CommandBuffer::destroy_image_view`] instead to defer destruction
/// until a submission completes.
pub fn destroy_image_view(image_view: ImageView) {
    crate::CONTEXT.get().expect("Not initialized").destroy_image_view(image_view);
}

pub fn create_sampler(sampler_desc: &SamplerDescription) -> Sampler {
    crate::CONTEXT.get().expect("Not initialized").create_sampler(sampler_desc)
}

/// Destroy a sampler immediately. The GPU must not still be using it.
pub fn destroy_sampler(sampler: Sampler) {
    crate::CONTEXT.get().expect("Not initialized").destroy_sampler(sampler);
}

/// Destroy a rasterization pipeline immediately. The GPU must not still be
/// using it.
pub fn destroy_rasterization_pipeline(pipeline: RasterizationPipeline) {
    crate::CONTEXT.get().expect("Not initialized").destroy_pipeline(pipeline.handle);
}

/// Destroy a compute pipeline immediately. The GPU must not still be using it.
pub fn destroy_compute_pipeline(pipeline: ComputePipeline) {
    crate::CONTEXT.get().expect("Not initialized").destroy_pipeline(pipeline.handle);
}

pub fn create_swapchain<W: HasDisplayHandle + HasWindowHandle>(window: &W, swapchain_description: &SwapchainDescription) -> Swapchain {
    let ctx = crate::CONTEXT.get().expect("Not initialized");
    let surface = Surface::create_surface(&ctx.instance, window);
    let inner = InnerSwapchain::new(&surface, swapchain_description, None, ctx);

    Swapchain {
        inner,
        surface,
    }
}

pub fn create_rasterization_pipeline(raster_pipeline_desc: &RasterizationPipelineDescription) -> RasterizationPipeline {
    crate::CONTEXT.get().unwrap().create_raster_pipeline(raster_pipeline_desc)
}

pub fn create_compute_pipeline(module: &ShaderModule) -> ComputePipeline {
    crate::CONTEXT.get().unwrap().create_compute_pipeline(module)
}

pub fn create_query_pool(query_count: u32) -> QueryPool {
    crate::CONTEXT.get().expect("Not initialized").create_query_pool(query_count)
}

/// A simple function to check if the counter has already been signaled
/// Not waits or anything
pub fn poll(counter: Counter) -> bool {
    crate::CONTEXT.get().expect("Not initialized").poll(counter)
}

/// Wait for a counter to be signaled CPU side.
pub fn wait(counter: Counter) {
    crate::CONTEXT.get().expect("Not initialized").wait(counter);
}

/// wait for all gpu work to be over
pub fn wait_idle() {
    crate::CONTEXT.get().expect("Not initialized").wait_idle();
}

/// began the recording of command buffer
pub fn record(queue_type: QueueType) -> CommandBuffer {
    crate::CONTEXT.get().expect("Not initialized").record(queue_type)
}

/// submit command buffers
pub fn submit(command_buffers: &[CommandBuffer]) -> Counter {
    crate::CONTEXT.get().expect("Not initialized").submit(command_buffers)
}

pub fn blas_build_sizes(desc: &BlasBuildSizesDescription) -> AccelerationStructureBuildSizes {
    crate::CONTEXT.get().expect("Not initialized").blas_build_sizes(desc)
}

pub fn tlas_build_sizes(desc: &TlasBuildSizesDescription) -> AccelerationStructureBuildSizes {
    crate::CONTEXT.get().expect("Not initialized").tlas_build_sizes(desc)
}

pub fn create_blas(desc: &BlasDescription) -> Blas {
    crate::CONTEXT.get().expect("Not initialized").create_blas(desc)
}

pub fn create_tlas(desc: &TlasDescription) -> Tlas {
    crate::CONTEXT.get().expect("Not initialized").create_tlas(desc)
}

/// Destroy a BLAS immediately. The GPU must not still be using it; record
/// [`CommandBuffer::destroy_blas`] instead to defer destruction until a
/// submission completes.
pub fn destroy_blas(blas: Blas) {
    crate::CONTEXT.get().expect("Not initialized").destroy_blas(blas);
}

/// Destroy a TLAS immediately. The GPU must not still be using it; record
/// [`CommandBuffer::destroy_tlas`] instead to defer destruction until a
/// submission completes.
pub fn destroy_tlas(tlas: Tlas) {
    crate::CONTEXT.get().expect("Not initialized").destroy_tlas(tlas);
}
