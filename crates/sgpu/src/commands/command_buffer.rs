use crate::{
    backend::{CommandBufferAllocation, Context, Device},
    commands::rendering_recorder::*,
    swapchain::AcquiredImage,
    *,
};
use ash::vk;
use slotmap::{DefaultKey, Key};
use smallvec::SmallVec;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum QueueType {
    Graphics = 0,
    Compute = 1,
    Transfer = 2,
}

impl QueueType {
    pub(crate) const QUEUE_TYPES: [QueueType; 3] = [
        QueueType::Graphics,
        QueueType::Compute,
        QueueType::Transfer,
    ];
}

bitflags::bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct PipelineStage: u64 {
        const NONE = 0;

        const TOP_OF_PIPE = vk::PipelineStageFlags2::TOP_OF_PIPE.as_raw();
        const BOTTOM_OF_PIPE = vk::PipelineStageFlags2::BOTTOM_OF_PIPE.as_raw();
        const DRAW_INDIRECT = vk::PipelineStageFlags2::DRAW_INDIRECT.as_raw();
        const VERTEX_INPUT = vk::PipelineStageFlags2::VERTEX_INPUT.as_raw();
        const VERTEX_SHADER = vk::PipelineStageFlags2::VERTEX_SHADER.as_raw();
        const TESSELLATION_CONTROL_SHADER = vk::PipelineStageFlags2::TESSELLATION_CONTROL_SHADER.as_raw();
        const TESSELLATION_EVALUATION_SHADER = vk::PipelineStageFlags2::TESSELLATION_EVALUATION_SHADER.as_raw();
        const GEOMETRY_SHADER = vk::PipelineStageFlags2::GEOMETRY_SHADER.as_raw();
        const FRAGMENT_SHADER = vk::PipelineStageFlags2::FRAGMENT_SHADER.as_raw();
        const EARLY_FRAGMENT_TESTS = vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS.as_raw();
        const LATE_FRAGMENT_TESTS = vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS.as_raw();
        const COLOR_ATTACHMENT_OUTPUT = vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT.as_raw();
        const COMPUTE_SHADER = vk::PipelineStageFlags2::COMPUTE_SHADER.as_raw();

        const ALL_TRANSFER = vk::PipelineStageFlags2::ALL_TRANSFER.as_raw();
        const TRANSFER = vk::PipelineStageFlags2::TRANSFER.as_raw();
        const COPY = vk::PipelineStageFlags2::COPY.as_raw();
        const RESOLVE = vk::PipelineStageFlags2::RESOLVE.as_raw();
        const BLIT = vk::PipelineStageFlags2::BLIT.as_raw();
        const CLEAR = vk::PipelineStageFlags2::CLEAR.as_raw();

        const RAY_TRACING_SHADER = vk::PipelineStageFlags2::RAY_TRACING_SHADER_KHR.as_raw();
        const ACCELERATION_STRUCTURE_BUILD = vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR.as_raw();
        const ACCELERATION_STRUCTURE_COPY = vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_COPY_KHR.as_raw();

        const HOST = vk::PipelineStageFlags2::HOST.as_raw();
        const ALL_GRAPHICS = vk::PipelineStageFlags2::ALL_GRAPHICS.as_raw();
        const ALL_COMMANDS = vk::PipelineStageFlags2::ALL_COMMANDS.as_raw();
    }
}

impl PipelineStage {
    #[inline]
    pub const fn to_vk(self) -> vk::PipelineStageFlags2 {
        vk::PipelineStageFlags2::from_raw(self.bits())
    }
}

// Render begin info
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RenderArea {
    pub offset: Offset2D,
    pub extent: Extent2D,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LoadOp {
    Load,
    Clear,
    DontCare,
}

impl LoadOp {
    #[inline]
    pub(crate) const fn to_vk(self) -> vk::AttachmentLoadOp {
        match self {
            Self::Load => vk::AttachmentLoadOp::LOAD,
            Self::Clear => vk::AttachmentLoadOp::CLEAR,
            Self::DontCare => vk::AttachmentLoadOp::DONT_CARE,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum StoreOp {
    Store,
    DontCare,
    None,
}

impl StoreOp {
    #[inline]
    pub(crate) const fn to_vk(self) -> vk::AttachmentStoreOp {
        match self {
            Self::Store => vk::AttachmentStoreOp::STORE,
            Self::DontCare => vk::AttachmentStoreOp::DONT_CARE,
            Self::None => vk::AttachmentStoreOp::NONE,
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ResolveMode {
    None,
    SampleZero,
    Average,
    Min,
    Max,
}

impl ResolveMode {
    #[inline]
    pub(crate) const fn to_vk(self) -> vk::ResolveModeFlags {
        match self {
            Self::None => vk::ResolveModeFlags::NONE,
            Self::SampleZero => vk::ResolveModeFlags::SAMPLE_ZERO,
            Self::Average => vk::ResolveModeFlags::AVERAGE,
            Self::Min => vk::ResolveModeFlags::MIN,
            Self::Max => vk::ResolveModeFlags::MAX,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub enum ClearValue {
    ColorFloat([f32; 4]),
    ColorInt([i32; 4]),
    ColorUint([u32; 4]),
    DepthStencil {
        depth: f32,
        stencil: u32,
    },
}

impl ClearValue {
    #[inline]
    pub(crate) const fn to_vk(self) -> vk::ClearValue {
        match self {
            Self::ColorFloat(v) => vk::ClearValue {
                color: vk::ClearColorValue { float32: v },
            },
            Self::ColorInt(v) => vk::ClearValue {
                color: vk::ClearColorValue { int32: v },
            },
            Self::ColorUint(v) => vk::ClearValue {
                color: vk::ClearColorValue { uint32: v },
            },
            Self::DepthStencil {
                depth,
                stencil,
            } => vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth,
                    stencil,
                },
            },
        }
    }

    /// Common helper for zero clear
    pub const fn black() -> Self {
        Self::ColorFloat([0.0, 0.0, 0.0, 1.0])
    }

    /// Common helper for white clear
    pub const fn white() -> Self {
        Self::ColorFloat([1.0, 1.0, 1.0, 1.0])
    }

    /// Common helper for depth clear
    pub const fn depth_one() -> Self {
        Self::DepthStencil {
            depth: 1.0,
            stencil: 0,
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
pub struct RenderingAttachment {
    pub image_view: ImageView,
    pub resolve_mode: ResolveMode,
    pub resolve_image_view: Option<ImageView>,
    pub load_op: LoadOp,
    pub store_op: StoreOp,
    pub clear_value: ClearValue,
}

impl Default for RenderingAttachment {
    fn default() -> Self {
        Self {
            image_view: ImageView {
                raw: ash::vk::ImageView::null(),
                id: DefaultKey::null(),
                sampled_index: u32::MAX,
                storage_index: u32::MAX,
            },
            resolve_image_view: None,
            load_op: LoadOp::Clear,
            store_op: StoreOp::Store,
            resolve_mode: ResolveMode::None,
            clear_value: ClearValue::ColorFloat([0.0, 0.0, 0.0, 0.0]),
        }
    }
}

bitflags::bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct RenderingFlags: u32 {
        const NONE = 0;
        const CONTENTS_SECONDARY_COMMAND_BUFFERS = vk::RenderingFlags::CONTENTS_SECONDARY_COMMAND_BUFFERS.as_raw();
        const SUSPENDING = vk::RenderingFlags::SUSPENDING.as_raw();
        const RESUMING = vk::RenderingFlags::RESUMING.as_raw();
    }
}

impl RenderingFlags {
    pub const fn to_vk(self) -> vk::RenderingFlags {
        vk::RenderingFlags::from_raw(self.bits())
    }
}
pub struct RenderingBeginInfo<'a> {
    pub render_area: RenderArea,
    pub rendering_flags: RenderingFlags,
    pub view_mask: u32,
    pub layer_count: u32,
    pub color_attachments: &'a [RenderingAttachment],
    pub depth_attachment: Option<RenderingAttachment>,
    pub stencil_attachment: Option<RenderingAttachment>,
}

impl<'a> Default for RenderingBeginInfo<'a> {
    fn default() -> Self {
        Self {
            render_area: RenderArea {
                offset: Offset2D { x: 0, y: 0 },
                extent: Extent2D {
                    width: 0,
                    height: 0,
                },
            },
            rendering_flags: RenderingFlags::NONE,
            view_mask: 0,
            layer_count: 1,
            color_attachments: &[],
            depth_attachment: None,
            stencil_attachment: None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct BufferCopyRegion {
    pub src_offset: u64,
    pub dst_offset: u64,
    pub size: u64,
}

pub struct CommandBuffer {
    pub(crate) handle: vk::CommandBuffer,
    pub(crate) queue: QueueType,
    pub(crate) cmd_alloc_info: CommandBufferAllocation,
    pub(crate) waits: SmallVec<[vk::SemaphoreSubmitInfo<'static>; 3]>,
    pub(crate) ctx: &'static Context,
    pub(crate) thread_id: std::thread::ThreadId,
    // (present semaphore signal, swapchain acquire fence, present state)
    pub(crate) present: Option<(vk::Semaphore, vk::Fence, usize)>,
    pub(crate) deferred_destroys: std::sync::Mutex<Vec<crate::backend::DeferredDestroy>>,
    pub(crate) submitted: std::sync::atomic::AtomicBool, // this is used in drop incase the buffer is never submitted
}

impl CommandBuffer {
    pub(crate) fn mark_submitted(&self) {
        self.submitted.store(true, std::sync::atomic::Ordering::Release);
    }

    pub(crate) fn take_deferred_destroys(&self) -> Vec<crate::backend::DeferredDestroy> {
        std::mem::take(&mut *self.deferred_destroys.lock().unwrap())
    }

    fn push_deferred(&mut self, action: crate::backend::DeferredDestroy) {
        self.deferred_destroys.get_mut().unwrap().push(action);
    }

    pub fn destroy_buffer(&mut self, buffer: Buffer) {
        let action = self.ctx.detach_buffer(buffer);
        self.push_deferred(action);
    }

    pub fn destroy_image(&mut self, image: Image) {
        if let Some(action) = self.ctx.detach_image_default_view(image) {
            self.push_deferred(action);
        }
        let action = self.ctx.detach_image(image);
        self.push_deferred(action);
    }

    pub fn destroy_image_view(&mut self, image_view: ImageView) {
        if let Some(action) = self.ctx.detach_image_view(image_view) {
            self.push_deferred(action);
        }
    }

    pub fn destroy_blas(&mut self, blas: Blas) {
        let action = self.ctx.detach_acceleration_structure(blas.id, None);
        self.push_deferred(action);
    }

    pub fn destroy_tlas(&mut self, tlas: Tlas) {
        let action = self.ctx.detach_acceleration_structure(tlas.id, Some(tlas.descriptor_index));
        self.push_deferred(action);
    }
}

impl Drop for CommandBuffer {
    fn drop(&mut self) {
        if !self.submitted.load(std::sync::atomic::Ordering::Acquire) {
            let deferred = std::mem::take(&mut *self.deferred_destroys.get_mut().unwrap());
            for action in deferred {
                self.ctx.destroy_deferred(action);
            }
            self.ctx.release_unsubmitted(self.thread_id, self.queue, self.cmd_alloc_info);
        }
    }
}

impl CommandBuffer {
    pub fn fill_buffer(&mut self, buffer: Buffer, offset: u64, size: u64, data: u32) {
        let ctx = self.ctx;

        unsafe {
            ctx.device.handle.cmd_fill_buffer(self.handle, buffer.raw, offset, size, data);
        }
    }

    pub fn reset_query_pool(&mut self, pool: &QueryPool, first_query: u32, query_count: u32) {
        unsafe {
            self.ctx.device.handle.cmd_reset_query_pool(self.handle, pool.raw, first_query, query_count);
        }
    }

    pub fn write_timestamp(&mut self, pool: &QueryPool, query: u32, stage: PipelineStage) {
        unsafe {
            self.ctx.device.handle.cmd_write_timestamp2(self.handle, stage.to_vk(), pool.raw, query);
        }
    }

    pub fn wait_for_swapchain_image(&mut self, image: &AcquiredImage) {
        self.waits.push(vk::SemaphoreSubmitInfo {
            semaphore: image.acquire_semaphore,
            value: 0,
            device_index: 0,
            stage_mask: vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            ..Default::default()
        });
    }

    /// Attach the acquired image's present signal and acquire-slot fence to
    /// this command buffer's submit. The terminal command buffer of a frame
    /// must call this before submission; `Swapchain::present` fails otherwise.
    pub fn signal_present_on_submit(&mut self, image: &AcquiredImage) {
        self.present = Some((image.present_semaphore, image.present_fence, image.present_state as usize));
    }

    pub fn wait_for(&mut self, counter: Counter, stage: PipelineStage) {
        let (queue, value) = counter.decode();

        let ctx = self.ctx;
        let semaphore = ctx.queues.get_queue(queue).semaphore;

        self.waits.push(vk::SemaphoreSubmitInfo {
            semaphore,
            value,
            device_index: 0,
            stage_mask: stage.to_vk(),
            ..Default::default()
        });
    }

    pub fn bind_compute_pipeline(&mut self, compute_pipeline: &ComputePipeline) {
        unsafe {
            self.ctx.device.handle.cmd_bind_pipeline(self.handle, vk::PipelineBindPoint::COMPUTE, compute_pipeline.handle);
        }
    }

    pub fn push_constants<T: Copy>(&mut self, data: &T) {
        let ctx = self.ctx;
        let bytes = unsafe { std::slice::from_raw_parts(data as *const T as *const u8, std::mem::size_of::<T>()) };
        unsafe {
            ctx.device.handle.cmd_push_constants(self.handle, ctx.bindless_descriptor_set.pipeline_layout, vk::ShaderStageFlags::ALL, 0, bytes);
        }
    }

    pub fn dispatch(&mut self, x: u32, y: u32, z: u32) {
        unsafe {
            self.ctx.device.handle.cmd_dispatch(self.handle, x, y, z);
        }
    }

    pub fn copy_buffer(&mut self, src_buffer: Buffer, dst_buffer: Buffer, buffer_copy_region: &[BufferCopyRegion]) {
        let ctx = self.ctx;

        unsafe {
            let regions = std::slice::from_raw_parts(buffer_copy_region.as_ptr().cast::<vk::BufferCopy>(), buffer_copy_region.len());

            ctx.device.handle.cmd_copy_buffer(self.handle, src_buffer.raw, dst_buffer.raw, regions);
        }
    }

    pub fn draw_indirect(&mut self, buffer: Buffer, offset: u64, draw_count: u32, stride: u32) {
        let ctx = self.ctx;
        unsafe {
            ctx.device.handle.cmd_draw_indirect(self.handle, buffer.raw, offset, draw_count, stride);
        }
    }

    pub fn draw_indexed_indirect(&mut self, buffer: Buffer, offset: u64, draw_count: u32, stride: u32) {
        let ctx = self.ctx;
        unsafe {
            ctx.device.handle.cmd_draw_indexed_indirect(self.handle, buffer.raw, offset, draw_count, stride);
        }
    }

    pub fn draw_indirect_count(&mut self, buffer: Buffer, offset: u64, count_buffer: Buffer, count_offset: u64, max_draw_count: u32, stride: u32) {
        let ctx = self.ctx;
        unsafe {
            ctx.device.handle.cmd_draw_indirect_count(self.handle, buffer.raw, offset, count_buffer.raw, count_offset, max_draw_count, stride);
        }
    }

    pub fn draw_indexed_indirect_count(&mut self, buffer: Buffer, offset: u64, count_buffer: Buffer, count_offset: u64, max_draw_count: u32, stride: u32) {
        let ctx = self.ctx;
        unsafe {
            ctx.device.handle.cmd_draw_indexed_indirect_count(self.handle, buffer.raw, offset, count_buffer.raw, count_offset, max_draw_count, stride);
        }
    }

    pub fn dispatch_indirect(&mut self, buffer: Buffer, offset: u64) {
        let ctx = self.ctx;
        unsafe {
            ctx.device.handle.cmd_dispatch_indirect(self.handle, buffer.raw, offset);
        }
    }

    pub fn update_buffer<T: Copy>(&mut self, buffer: Buffer, offset: u64, data: &[T]) {
        let ctx = self.ctx;
        let ptr = data.as_ptr() as *const u8;
        let len = std::mem::size_of_val(data);
        unsafe {
            ctx.device.handle.cmd_update_buffer(self.handle, buffer.raw, offset, std::slice::from_raw_parts(ptr, len));
        }
    }

    pub fn copy_buffer_to_image(&mut self, src_buffer: Buffer, dst_image: Image, regions: &[BufferImageCopyRegion]) {
        let ctx = self.ctx;
        let regions_vk: SmallVec<[vk::BufferImageCopy; 4]> = regions.iter().map(|r| r.to_vk(dst_image.format)).collect();
        unsafe {
            ctx.device.handle.cmd_copy_buffer_to_image(self.handle, src_buffer.raw, dst_image.raw, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &regions_vk);
        }
    }

    pub fn copy_image_to_buffer(&mut self, src_image: Image, dst_buffer: Buffer, regions: &[BufferImageCopyRegion]) {
        let ctx = self.ctx;
        let regions_vk: SmallVec<[vk::BufferImageCopy; 4]> = regions.iter().map(|r| r.to_vk(src_image.format)).collect();
        unsafe {
            ctx.device.handle.cmd_copy_image_to_buffer(self.handle, src_image.raw, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, dst_buffer.raw, &regions_vk);
        }
    }

    pub fn copy_image(&mut self, src_image: Image, dst_image: Image, region: &ImageCopyRegion) {
        let ctx = self.ctx;
        let region_vk = region.to_vk(src_image.format, dst_image.format);
        unsafe {
            ctx.device.handle.cmd_copy_image(self.handle, src_image.raw, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, dst_image.raw, vk::ImageLayout::TRANSFER_DST_OPTIMAL, std::slice::from_ref(&region_vk));
        }
    }

    pub fn blit_image(&mut self, src_image: Image, dst_image: Image, regions: &[BlitRegion], filter: Filter) {
        let ctx = self.ctx;
        let regions_vk: SmallVec<[vk::ImageBlit; 4]> = regions.iter().map(|r| r.to_vk(src_image.format, dst_image.format)).collect();
        unsafe {
            ctx.device.handle.cmd_blit_image(self.handle, src_image.raw, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, dst_image.raw, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &regions_vk, filter.to_vk());
        }
    }

    pub fn build_blas(&mut self, mode: BlasBuild, scratch: Buffer) {
        let ctx = self.ctx;
        let dst = mode.dst();

        let (flags, geometries) = {
            let guard = ctx.acceleration_structures.read().unwrap();
            let inner = guard.get(dst.id).expect("Invalid Blas");
            assert!(inner.max_instances.is_none(), "Not a Blas");
            (inner.flags, inner.geometries.clone())
        };

        let geo = blas_geometry_vk(&geometries);
        let scratch_address = align_up(scratch.device_address, ctx.device.as_scratch_alignment);

        let build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
            .flags(flags.to_vk())
            .mode(mode.to_vk())
            .src_acceleration_structure(mode.src().map_or(vk::AccelerationStructureKHR::null(), |src| src.raw))
            .dst_acceleration_structure(dst.raw)
            .geometries(&geo.geometries)
            .scratch_data(vk::DeviceOrHostAddressKHR {
                device_address: scratch_address,
            });

        unsafe {
            ctx.device.acceleration_structure_funcs.as_ref().expect("Ray tracing must be enabled for Acceleration structures").cmd_build_acceleration_structures(self.handle, &[build_info], &[&geo.ranges]);
        }
    }

    pub fn build_tlas(&mut self, mode: TlasBuild, instances: Buffer, instance_count: u32, scratch: Buffer) {
        let ctx = self.ctx;
        let dst = mode.dst();
        let (flags, max_instances) = {
            let guard = ctx.acceleration_structures.read().unwrap();
            let inner = guard.get(dst.id).expect("Invalid Tlas");
            (inner.flags, inner.max_instances.expect("Not a Tlas"))
        };

        assert!(instance_count > 0, "A TLAS needs at least one instance");
        assert!(instance_count <= max_instances, "TLAS was sized for {max_instances} instances, build requested {instance_count}");
        let needed = u64::from(instance_count).checked_mul(BLAS_INSTANCE_SIZE).expect("TLAS instance buffer size overflows u64");
        assert!(needed <= instances.size, "TLAS build needs {needed} bytes for {instance_count} instances, instance buffer holds {}", instances.size);

        let (geometry, range) = Device::tlas_geometry_vk(instances.device_address, instance_count);
        let geometries = [geometry];
        let scratch_address = align_up(scratch.device_address, ctx.device.as_scratch_alignment);

        let src_acceleration_structure = mode.src().map_or(vk::AccelerationStructureKHR::null(), |src| src.raw);

        let build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default().ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL).flags(flags.to_vk()).mode(mode.to_vk()).src_acceleration_structure(src_acceleration_structure).dst_acceleration_structure(dst.raw).geometries(&geometries).scratch_data(
            vk::DeviceOrHostAddressKHR {
                device_address: scratch_address,
            },
        );

        unsafe {
            ctx.device.acceleration_structure_funcs.as_ref().expect("Ray tracing must be enabled for Acceleration structures").cmd_build_acceleration_structures(self.handle, &[build_info], &[&[range]]);
        }
    }

    pub fn begin_rendering<F: FnOnce(RenderRecorder)>(&mut self, rendering_begin_info: &RenderingBeginInfo, f: F) {
        let ctx = self.ctx;
        let mut color_attachment_info = SmallVec::<[vk::RenderingAttachmentInfo; 3]>::new();

        for color_attachement in rendering_begin_info.color_attachments {
            color_attachment_info.push({
                vk::RenderingAttachmentInfo::default()
                    .resolve_mode(color_attachement.resolve_mode.to_vk())
                    .image_view(color_attachement.image_view.raw)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .resolve_image_view(color_attachement.resolve_image_view.map(|i| i.raw).unwrap_or(vk::ImageView::null()))
                    .resolve_image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(color_attachement.load_op.to_vk())
                    .store_op(color_attachement.store_op.to_vk())
                    .clear_value(color_attachement.clear_value.to_vk())
            })
        }

        let mut rendering_info = vk::RenderingInfo::default().flags(rendering_begin_info.rendering_flags.to_vk()).color_attachments(color_attachment_info.as_slice()).layer_count(rendering_begin_info.layer_count).view_mask(rendering_begin_info.view_mask).render_area(vk::Rect2D {
            extent: rendering_begin_info.render_area.extent.to_vk(),
            offset: rendering_begin_info.render_area.offset.to_vk(),
        });

        let depth_attachment_info: vk::RenderingAttachmentInfo;
        let stencil_attachment_info: vk::RenderingAttachmentInfo;

        // Adding the optinal depth and stencil attachment
        if let Some(depth_attachment) = rendering_begin_info.depth_attachment {
            depth_attachment_info = vk::RenderingAttachmentInfo::default()
                .resolve_mode(depth_attachment.resolve_mode.to_vk())
                .image_view(depth_attachment.image_view.raw)
                .image_layout(match depth_attachment.store_op {
                    StoreOp::None => vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                    _ => vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                })
                .resolve_image_view(depth_attachment.resolve_image_view.map(|i| i.raw).unwrap_or(vk::ImageView::null()))
                .resolve_image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                .load_op(depth_attachment.load_op.to_vk())
                .store_op(depth_attachment.store_op.to_vk())
                .clear_value(depth_attachment.clear_value.to_vk());

            rendering_info = rendering_info.depth_attachment(&depth_attachment_info);
        }

        if let Some(stencil_attachment) = rendering_begin_info.stencil_attachment {
            stencil_attachment_info = vk::RenderingAttachmentInfo::default()
                .resolve_mode(stencil_attachment.resolve_mode.to_vk())
                .image_view(stencil_attachment.image_view.raw)
                .image_layout(match stencil_attachment.store_op {
                    StoreOp::None => vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                    _ => vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                })
                .resolve_image_view(stencil_attachment.resolve_image_view.map(|i| i.raw).unwrap_or(vk::ImageView::null()))
                .resolve_image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                .load_op(stencil_attachment.load_op.to_vk())
                .store_op(stencil_attachment.store_op.to_vk())
                .clear_value(stencil_attachment.clear_value.to_vk());

            rendering_info = rendering_info.stencil_attachment(&stencil_attachment_info);
        }

        unsafe {
            ctx.device.handle.cmd_begin_rendering(self.handle, &rendering_info);
        }

        f(RenderRecorder {
            cmd_buffer: self.handle,
            ctx: self.ctx,
        });

        unsafe {
            ctx.device.handle.cmd_end_rendering(self.handle);
        }
    }
}

fn align_up(value: u64, alignment: u64) -> u64 {
    value.div_ceil(alignment) * alignment
}
