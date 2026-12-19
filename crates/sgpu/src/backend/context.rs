use crate::{
    AccelerationStructureBuildSizes, Blas, BlasBuildSizesDescription, BlasDescription, Buffer, BufferDescription, BufferUsage, ComputePipeline, Counter, Image, ImageDescription, ImageUsage, ImageView, ImageViewDescription, MemoryType, PooledResourceDescription, ResourceRequirements, Sampler,
    SamplerDescription, Tlas, TlasBuildSizesDescription, TlasDescription,
    api::SgpuInititizationInfo,
    backend::{
        commands::*,
        descriptors::BindlessDescriptorSet,
        device::Device,
        resources::{InnerAccelerationStructure, InnerBuffer, InnerImage, InnerImageView},
    },
    commands::{CommandBuffer, QueueType},
    pipeline::{RasterizationPipeline, RasterizationPipelineDescription, ShaderModule},
    query::QueryPool,
};

use super::instance::Instance;
use ash::vk;
use gpu_allocator::vulkan::{Allocation, AllocationCreateDesc, AllocationScheme};
use slotmap::{DefaultKey, SlotMap};
use smallvec::SmallVec;

use std::{
    collections::HashMap,
    sync::{
        Arc, Mutex, RwLock,
        atomic::{AtomicBool, Ordering},
    },
    thread::ThreadId,
};

pub(crate) enum DeferredDestroy {
    Buffer(InnerBuffer, Option<u32>),
    Image(InnerImage),
    ImageView(InnerImageView, Option<u32>, Option<u32>),
    AccelerationStructure(InnerAccelerationStructure, Option<u32>),
}

struct DeferredEntry {
    /// (queue index in Context::queues.queues, timeline value that must finish for this resource to be destroyed)
    pending: SmallVec<[(usize, u64); 3]>,
    action: DeferredDestroy,
}

#[derive(Default)]
struct DeferredQueue {
    entries: Vec<DeferredEntry>,
}

pub(crate) struct Context {
    pub(crate) instance: Instance,
    pub(crate) device: Device,
    pub(crate) bindless_descriptor_set: BindlessDescriptorSet,

    pub(crate) queues: Queues,

    pub(crate) buffers: RwLock<SlotMap<DefaultKey, InnerBuffer>>,
    pub(crate) images: RwLock<SlotMap<DefaultKey, InnerImage>>,
    pub(crate) image_views: RwLock<SlotMap<DefaultKey, InnerImageView>>,
    pub(crate) samplers: RwLock<SlotMap<DefaultKey, vk::Sampler>>,
    pub(crate) acceleration_structures: RwLock<SlotMap<DefaultKey, InnerAccelerationStructure>>,

    pub(crate) thread_cmd_pool_pool: RwLock<HashMap<ThreadId, ThreadCommandPools>>,

    deferred: Mutex<DeferredQueue>,
    deferred_scheduled: AtomicBool,
}

impl Context {
    pub(crate) fn new(init_info: &SgpuInititizationInfo) -> Context {
        let instance = Instance::new(init_info);
        let device = Device::new(init_info, &instance);
        let queues = device.get_queues();
        let bindless_set = BindlessDescriptorSet::new(&device, device.bindless_limits);

        Context {
            instance,
            device,
            queues,
            bindless_descriptor_set: bindless_set,

            buffers: RwLock::new(Default::default()),
            images: RwLock::new(Default::default()),
            image_views: RwLock::new(Default::default()),
            samplers: RwLock::new(Default::default()),
            acceleration_structures: RwLock::new(Default::default()),

            thread_cmd_pool_pool: RwLock::new(HashMap::new()),

            deferred: Mutex::new(DeferredQueue::default()),
            deferred_scheduled: AtomicBool::new(false),
        }
    }

    /// Destroys deferred resources whose referencing submissions have completed.
    pub(crate) fn flush_deferred(&self) {
        if !self.deferred_scheduled.load(Ordering::Acquire) {
            return;
        }

        let ready = {
            let mut deferred = self.deferred.lock().unwrap();
            if deferred.entries.is_empty() {
                self.deferred_scheduled.store(false, Ordering::Release);
                return;
            }

            let completed: SmallVec<[u64; 3]> = self.queues.queues.iter().map(|queue| unsafe { self.device.handle.get_semaphore_counter_value(queue.semaphore).unwrap_or(0) }).collect();

            let mut ready = Vec::new();
            let mut pending_entries = Vec::with_capacity(deferred.entries.len());
            for entry in deferred.entries.drain(..) {
                let done = entry.pending.iter().all(|&(queue, value)| completed.get(queue).copied().unwrap_or(0) >= value);
                if done {
                    ready.push(entry.action);
                } else {
                    pending_entries.push(entry);
                }
            }
            deferred.entries = pending_entries;
            self.deferred_scheduled.store(!deferred.entries.is_empty(), Ordering::Release);
            ready
        };

        for action in ready {
            self.destroy_deferred(action);
        }
    }

    /// Destroys one resource detached for deferred destruction. Descriptor
    /// slots are cleared and released before the Vulkan destroy.
    pub(crate) fn destroy_deferred(&self, action: DeferredDestroy) {
        match action {
            DeferredDestroy::Buffer(inner, descriptor_index) => {
                if let Some(index) = descriptor_index {
                    self.bindless_descriptor_set.release_buffer_descriptor(&self.device, index);
                }
                self.device.destroy_buffer(inner);
            }
            DeferredDestroy::Image(inner) => {
                self.device.destroy_image(inner);
            }
            DeferredDestroy::ImageView(inner, sampled_index, storage_index) => {
                self.bindless_descriptor_set.release_image_view_descriptors(&self.device, sampled_index, storage_index);
                self.device.destroy_image_view(inner);
            }
            DeferredDestroy::AccelerationStructure(inner, descriptor_index) => {
                if let Some(index) = descriptor_index {
                    self.bindless_descriptor_set.release_acceleration_structure_descriptor(&self.device, index);
                }
                self.device.destroy_acceleration_structure(inner);
            }
        }
    }

    pub(crate) fn create_buffer(&self, desc: &BufferDescription) -> Buffer {
        let inner_buffer = self.device.create_buffer(desc);
        let buffer = inner_buffer.buffer;
        let device_address = inner_buffer.device_address;
        let id = self.buffers.write().unwrap().insert(inner_buffer);
        let descriptor_index = if desc.usage.contains(BufferUsage::STORAGE) {
            self.bindless_descriptor_set.allocate_buffer_descriptor(&self.device, buffer)
        } else {
            u32::MAX
        };

        Buffer {
            raw: buffer,
            id,
            device_address,
            size: desc.size,
            descriptor_index,
        }
    }

    pub fn as_slice<T>(&self, buffer: &Buffer) -> &[T] {
        assert!(std::mem::size_of::<T>() > 0, "size must be > 0");

        let guard = self.buffers.read().unwrap();
        let inner = guard.get(buffer.id).expect("Invalid Buffer");
        let mapped_ptr = inner.mapped_ptr.expect("Buffer needs to be host visible for slice");
        let len = inner.size as usize / std::mem::size_of::<T>();
        unsafe { std::slice::from_raw_parts(mapped_ptr as *const T, len) }
    }

    // SAFETY: returns a slice over persistently mapped buffer memory.
    // The caller must not destroy the buffer while the slice is alive.
    #[allow(clippy::mut_from_ref)]
    pub fn as_mut_slice<T>(&self, buffer: &Buffer) -> &mut [T] {
        assert!(std::mem::size_of::<T>() > 0, "size must be > 0");

        let mut guard = self.buffers.write().unwrap();
        let inner = guard.get_mut(buffer.id).expect("Invalid Buffer");
        let mapped_ptr = inner.mapped_ptr.expect("Buffer needs to be host visible for slice");
        let len = inner.size as usize / std::mem::size_of::<T>();
        unsafe { std::slice::from_raw_parts_mut(mapped_ptr as *mut T, len) }
    }

    /// Detach a buffer from the context for deferred destruction by a
    /// command buffer.
    pub(crate) fn detach_buffer(&self, buffer: Buffer) -> DeferredDestroy {
        let inner = self.buffers.write().unwrap().remove(buffer.id).expect("Tried destroy buffer twice");
        let descriptor_index = (buffer.descriptor_index != u32::MAX).then_some(buffer.descriptor_index);
        DeferredDestroy::Buffer(inner, descriptor_index)
    }

    pub(crate) fn destroy_buffer(&self, buffer: Buffer) {
        let inner = self.buffers.write().unwrap().remove(buffer.id).expect("Tried destroy buffer twice");
        if buffer.descriptor_index != u32::MAX {
            self.bindless_descriptor_set.release_buffer_descriptor(&self.device, buffer.descriptor_index);
        }
        self.device.destroy_buffer(inner);
    }

    pub(crate) fn create_image(&self, desc: &ImageDescription) -> Image {
        let inner_image = self.device.create_image(desc);
        let raw_image = inner_image.image;
        let format = inner_image.format;
        let id = self.images.write().unwrap().insert(inner_image);

        let mut image = Image {
            raw: raw_image,
            default_view: ImageView::default(),
            id,
            format,
        };
        image.default_view = self.create_image_view(&desc.default_view, image);
        image
    }

    pub(crate) fn image_requirements(&self, desc: &ImageDescription, aliased: bool) -> ResourceRequirements {
        let requirements = self.device.image_requirements(desc, aliased);
        ResourceRequirements {
            size: requirements.size,
            alignment: requirements.alignment,
            memory_type_bits: requirements.memory_type_bits,
        }
    }

    pub(crate) fn buffer_requirements(&self, desc: &BufferDescription) -> ResourceRequirements {
        let requirements = self.device.buffer_requirements(desc);
        ResourceRequirements {
            size: requirements.size,
            alignment: requirements.alignment,
            memory_type_bits: requirements.memory_type_bits,
        }
    }

    /// Creates one transient heap and binds a pooled instance per member at
    /// its scheduled offset. The heap's location, size, alignment and
    /// memory-type bits are re-derived from each member's exact create info
    /// (including the image alias flag). One heap + one instance set per
    /// call; per-slot heaps come from calling it once per slot.
    pub(crate) fn create_pooled_resources(&self, plan: &PooledResourceDescription<'_>) -> (Vec<Image>, Vec<Buffer>) {
        let mut memory_type: Option<MemoryType> = None;
        let mut alignment = 1u64;
        let mut memory_type_bits = u32::MAX;
        let mut end = 0u64;

        let members = plan.images.iter().map(|member| (member.desc.memory_type, self.device.image_requirements(&member.desc, member.aliased), member.offset)).chain(plan.buffers.iter().map(|member| (member.desc.memory_type, self.device.buffer_requirements(&member.desc), member.offset)));
        for (member_type, requirements, offset) in members {
            end = (offset + requirements.size).max(end);
            alignment = alignment.max(requirements.alignment);
            memory_type_bits &= requirements.memory_type_bits;
            match memory_type {
                Some(existing) => assert_eq!(existing, member_type, "pooled plan mixes memory types ({existing:?} vs {member_type:?})"),
                None => memory_type = Some(member_type),
            }
        }

        let Some(memory_type) = memory_type else {
            return (Vec::new(), Vec::new());
        };
        assert_ne!(memory_type_bits, 0, "pooled resources have no common memory type");

        // Heap size rounded up to the aggregate alignment.
        let heap_size = end.div_ceil(alignment).max(1) * alignment;

        let linear = plan.images.is_empty();

        let allocation: Arc<Allocation> = Arc::new(
            self.device
                .allocator
                .lock()
                .unwrap()
                .allocate(&AllocationCreateDesc {
                    name: &format!("taskgraph-heap-{:?}", memory_type),
                    requirements: vk::MemoryRequirements {
                        size: heap_size,
                        alignment,
                        memory_type_bits,
                    },
                    location: memory_type.to_vk(),
                    linear,
                    allocation_scheme: AllocationScheme::GpuAllocatorManaged,
                })
                .expect("Failed to allocate transient heap"),
        );

        let pooled_images: Vec<Image> = plan
            .images
            .iter()
            .map(|member| {
                let inner = self.device.create_pooled_image(&member.desc, allocation.clone(), member.offset, member.aliased);
                let raw = inner.image;
                let format = inner.format;
                let id = self.images.write().unwrap().insert(inner);

                let mut image = Image {
                    raw,
                    default_view: ImageView::default(),
                    id,
                    format,
                };
                image.default_view = self.create_image_view(&member.desc.default_view, image);
                image
            })
            .collect();

        let pooled_buffers: Vec<Buffer> = plan
            .buffers
            .iter()
            .map(|member| {
                let inner = self.device.create_pooled_buffer(&member.desc, allocation.clone(), member.offset);
                let buffer = inner.buffer;
                let device_address = inner.device_address;
                let size = inner.size;
                let id = self.buffers.write().unwrap().insert(inner);

                let descriptor_index = if member.desc.usage.contains(BufferUsage::STORAGE) {
                    self.bindless_descriptor_set.allocate_buffer_descriptor(&self.device, buffer)
                } else {
                    u32::MAX
                };

                Buffer {
                    raw: buffer,
                    id,
                    device_address,
                    size,
                    descriptor_index,
                }
            })
            .collect();

        (pooled_images, pooled_buffers)
    }

    pub(crate) fn create_image_view(&self, desc: &ImageViewDescription, image: Image) -> ImageView {
        let usage = {
            let images = self.images.read().unwrap();
            images.get(image.id).expect("Invalid image Id").usage
        };
        self.create_image_view_with_usage(desc, image, usage)
    }

    pub(crate) fn create_image_view_with_usage(&self, desc: &ImageViewDescription, image: Image, usage: ImageUsage) -> ImageView {
        let inner_view = {
            let images = self.images.read().unwrap();
            let inner_image = images.get(image.id).expect("Invalid image Id");
            assert!(inner_image.usage.contains(usage), "ImageView usage {usage:?} is not supported by image usage {:?}", inner_image.usage);
            self.device.create_image_view(inner_image, desc, usage)
        };

        let raw = inner_view.view;
        let view_usage = inner_view.usage;
        let id = self.image_views.write().unwrap().insert(inner_view);

        // Descriptor bindings follow the view's usage, not every usage the
        // underlying image happens to support.
        let (sampled_index, storage_index) = self.bindless_descriptor_set.allocate_image_view_descriptors(&self.device, raw, view_usage);

        ImageView {
            raw,
            id,
            sampled_index,
            storage_index,
        }
    }

    pub(crate) fn create_sampler(&self, desc: &SamplerDescription) -> Sampler {
        let sampler = self.device.create_sampler(desc);
        let id = self.samplers.write().unwrap().insert(sampler);
        let descriptor_index = self.bindless_descriptor_set.allocate_sampler_descriptor(&self.device, sampler);

        Sampler {
            raw: sampler,
            id,
            descriptor_index,
        }
    }

    pub(crate) fn destroy_sampler(&self, sampler: Sampler) {
        self.samplers.write().unwrap().remove(sampler.id).expect("Tried to destroy Sampler twice");
        self.bindless_descriptor_set.release_sampler_descriptor(&self.device, sampler.descriptor_index);
        self.device.destroy_sampler(sampler.raw);
    }

    pub(crate) fn blas_build_sizes(&self, desc: &BlasBuildSizesDescription) -> AccelerationStructureBuildSizes {
        self.device.blas_build_sizes(desc)
    }

    pub(crate) fn tlas_build_sizes(&self, desc: &TlasBuildSizesDescription) -> AccelerationStructureBuildSizes {
        self.device.tlas_build_sizes(desc)
    }

    pub(crate) fn create_blas(&self, desc: &BlasDescription) -> Blas {
        let geo_types: Vec<_> = desc.geometries.iter().map(|geo| geo.to_type()).collect();
        let sizes = self.device.blas_build_sizes(&BlasBuildSizesDescription {
            geometries: &geo_types,
            flags: desc.flags,
        });

        {
            let buffers = self.buffers.read().unwrap();
            let storage = buffers.get(desc.buffer.id).expect("Invalid BLAS storage buffer");
            assert!(desc.offset + sizes.as_size <= storage.size, "BLAS region at offset {} + size {} exceeds its buffer of {} bytes", desc.offset, sizes.as_size, storage.size);
        }

        let (raw, device_address) = self.device.create_acceleration_structure(sizes.as_size, desc.offset, desc.buffer, vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL);
        let inner = InnerAccelerationStructure {
            accel: raw,
            device_address,
            flags: desc.flags,
            max_instances: None,
            geometries: desc.geometries.to_vec(),
        };
        let device_address = inner.device_address;
        let id = self.acceleration_structures.write().unwrap().insert(inner);

        Blas {
            raw,
            device_address,
            id,
        }
    }

    pub(crate) fn create_tlas(&self, desc: &TlasDescription) -> Tlas {
        assert!(desc.max_instances > 0, "A TLAS needs room for at least one instance");

        let sizes = self.device.tlas_build_sizes(&TlasBuildSizesDescription {
            max_instances: desc.max_instances,
            flags: desc.flags,
        });

        {
            let buffers = self.buffers.read().unwrap();
            let storage = buffers.get(desc.buffer.id).expect("Invalid TLAS storage buffer");
            assert!(desc.offset + sizes.as_size <= storage.size, "TLAS at offset {} + size {} exceeds its buffer of {} bytes", desc.offset, sizes.as_size, storage.size);
        }

        let (raw, device_address) = self.device.create_acceleration_structure(sizes.as_size, desc.offset, desc.buffer, vk::AccelerationStructureTypeKHR::TOP_LEVEL);
        let inner = InnerAccelerationStructure {
            accel: raw,
            device_address,
            flags: desc.flags,
            max_instances: Some(desc.max_instances),
            geometries: Vec::new(),
        };
        let device_address = inner.device_address;
        let id = self.acceleration_structures.write().unwrap().insert(inner);

        // Bindless slot for the descriptor array route into shaders
        let descriptor_index = self.bindless_descriptor_set.allocate_acceleration_structure_descriptor(&self.device, raw);

        Tlas {
            raw,
            device_address,
            id,
            descriptor_index,
        }
    }

    pub(crate) fn detach_acceleration_structure(&self, id: DefaultKey, descriptor_index: Option<u32>) -> DeferredDestroy {
        let inner = self.acceleration_structures.write().unwrap().remove(id).expect("Tried to destroy acceleration structure twice");
        DeferredDestroy::AccelerationStructure(inner, descriptor_index)
    }

    pub(crate) fn destroy_blas(&self, blas: Blas) {
        let inner = self.acceleration_structures.write().unwrap().remove(blas.id).expect("Tried to destroy Blas twice");
        self.device.destroy_acceleration_structure(inner);
    }

    pub(crate) fn destroy_tlas(&self, tlas: Tlas) {
        let inner = self.acceleration_structures.write().unwrap().remove(tlas.id).expect("Tried to destroy Tlas twice");
        self.bindless_descriptor_set.release_acceleration_structure_descriptor(&self.device, tlas.descriptor_index);
        self.device.destroy_acceleration_structure(inner);
    }

    pub(crate) fn destroy_pipeline(&self, pipeline: ash::vk::Pipeline) {
        self.device.destroy_pipeline(pipeline);
    }

    pub(crate) fn destroy_query_pool(&self, pool: vk::QueryPool) {
        self.device.destroy_query_pool(pool);
    }

    pub(crate) fn detach_image(&self, image: Image) -> DeferredDestroy {
        let inner = self.images.write().unwrap().remove(image.id).expect("Tried to destroy Image twice");
        DeferredDestroy::Image(inner)
    }

    pub(crate) fn detach_image_default_view(&self, image: Image) -> Option<DeferredDestroy> {
        let view = self.image_views.write().unwrap().remove(image.default_view.id);
        view.map(|inner| {
            let sampled = (image.default_view.sampled_index != u32::MAX).then_some(image.default_view.sampled_index);
            let storage = (image.default_view.storage_index != u32::MAX).then_some(image.default_view.storage_index);
            DeferredDestroy::ImageView(inner, sampled, storage)
        })
    }

    pub(crate) fn destroy_image(&self, image: Image) {
        let inner = self.images.write().unwrap().remove(image.id).expect("Tried to destroy Image twice");
        self.destroy_image_view(image.default_view);
        self.device.destroy_image(inner);
    }

    pub(crate) fn detach_image_view(&self, image_view: ImageView) -> Option<DeferredDestroy> {
        let inner = self.image_views.write().unwrap().remove(image_view.id)?;
        let sampled = (image_view.sampled_index != u32::MAX).then_some(image_view.sampled_index);
        let storage = (image_view.storage_index != u32::MAX).then_some(image_view.storage_index);
        Some(DeferredDestroy::ImageView(inner, sampled, storage))
    }

    pub(crate) fn destroy_image_view(&self, image_view: ImageView) {
        if let Some(inner) = self.image_views.write().unwrap().remove(image_view.id) {
            let sampled = (image_view.sampled_index != u32::MAX).then_some(image_view.sampled_index);
            let storage = (image_view.storage_index != u32::MAX).then_some(image_view.storage_index);
            self.bindless_descriptor_set.release_image_view_descriptors(&self.device, sampled, storage);
            self.device.destroy_image_view(inner);
        }
    }

    pub(crate) fn create_raster_pipeline(&self, dec: &RasterizationPipelineDescription) -> RasterizationPipeline {
        self.device.create_raster_pipeline(&self.bindless_descriptor_set, dec)
    }

    pub(crate) fn create_compute_pipeline(&self, module: &ShaderModule) -> ComputePipeline {
        self.device.create_compute_pipeline(&self.bindless_descriptor_set, module)
    }

    pub(crate) fn pipeline_cache_data(&self) -> Option<Vec<u8>> {
        self.device.pipeline_cache_data()
    }

    pub(crate) fn merge_pipeline_cache_data(&self, data: &[u8]) -> Result<(), crate::SgpuError> {
        self.device.merge_pipeline_cache_data(data).map_err(crate::SgpuError::from)
    }

    pub(crate) fn create_query_pool(&self, query_count: u32) -> QueryPool {
        QueryPool {
            raw: self.device.create_query_pool(query_count),
            query_count,
        }
    }

    pub(crate) fn poll(&self, counter: Counter) -> bool {
        let (queue_type, value) = counter.decode();
        let done = self.queues.get_queue(queue_type).poll(&self.device, value);
        self.flush_deferred();
        done
    }

    pub(crate) fn wait_idle(&self) {
        self.device.wait_idle();
        self.flush_deferred();
    }

    pub(crate) fn wait(&self, counter: Counter) {
        let (queue_type, value) = counter.decode();
        self.device.wait_queue(self.queues.get_queue(queue_type), value);
        self.flush_deferred();
    }

    pub(crate) fn record(&'static self, queue_type: QueueType) -> CommandBuffer {
        let thread_id = std::thread::current().id();
        {
            let mut pools = self.thread_cmd_pool_pool.write().unwrap();
            if let Some(thread_pools) = pools.get_mut(&thread_id) {
                return thread_pools.record(queue_type, self);
            }
        }
        let new_pools = self.device.create_thread_command_pools(self);
        let mut pools = self.thread_cmd_pool_pool.write().unwrap();
        let thread_pools = pools.entry(thread_id).or_insert(new_pools);
        thread_pools.record(queue_type, self)
    }

    pub(crate) fn submit(&self, command_buffers: &[CommandBuffer]) -> Counter {
        let queue_type = command_buffers[0].queue;

        debug_assert!(command_buffers.iter().all(|c| c.queue == queue_type), "All command buffers must be from the same queue");

        let counter = self.queues.get_queue(queue_type).submit(&self.device, command_buffers);

        // Collect deferred destructions
        let deferred = command_buffers.iter().flat_map(|cmd| cmd.take_deferred_destroys());
        let (submit_queue, value) = counter.decode();
        let queue_index = self.queues.queue_type_to_queue[submit_queue as usize];
        let pending = smallvec::smallvec![(queue_index, value)];
        {
            let mut queue = self.deferred.lock().unwrap();
            for action in deferred {
                queue.entries.push(DeferredEntry {
                    pending: pending.clone(),
                    action,
                });
                self.deferred_scheduled.store(true, Ordering::Release);
            }
        }

        // Mark all submitted command buffers as in flight
        {
            let mut pools = self.thread_cmd_pool_pool.write().unwrap();
            for cmd in command_buffers {
                debug_assert_eq!(cmd.queue, queue_type, "All command buffers must be from the same queue");
                cmd.mark_submitted();
                if let Some(thread_pools) = pools.get_mut(&cmd.thread_id) {
                    thread_pools.mark_submitted(cmd.queue, cmd.cmd_alloc_info, counter);
                }
            }
        }

        self.flush_deferred();
        counter
    }

    /// Called by `CommandBuffer::drop` when a recorded buffer was never
    /// submitted. Returns its slot to the pool and resets the Vulkan buffer.
    pub(crate) fn release_unsubmitted(&self, thread_id: ThreadId, queue_type: QueueType, cmd_alloc_info: CommandBufferAllocation) {
        let mut pools = self.thread_cmd_pool_pool.write().unwrap();
        if let Some(thread_pools) = pools.get_mut(&thread_id) {
            thread_pools.release_unsubmitted(queue_type, cmd_alloc_info);
        }
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        unsafe {
            self.device.handle.device_wait_idle().ok();
        }
        // Destroy pools while the device is still alive.
        self.thread_cmd_pool_pool.write().unwrap().clear();

        // Everything is idle, so queued deferred destroys can be destroyed now.
        self.flush_deferred();
        let ready: Vec<DeferredDestroy> = self.deferred.lock().unwrap().entries.drain(..).map(|entry| entry.action).collect();
        for action in ready {
            self.destroy_deferred(action);
        }

        self.image_views.write().unwrap().drain().for_each(|(_, view)| self.device.destroy_image_view(view));
        self.buffers.write().unwrap().drain().for_each(|(_, buffer)| self.device.destroy_buffer(buffer));
        self.images.write().unwrap().drain().for_each(|(_, img)| self.device.destroy_image(img));
        self.samplers.write().unwrap().drain().for_each(|(_, sampler)| self.device.destroy_sampler(sampler));
        self.acceleration_structures.write().unwrap().drain().for_each(|(_, inner)| self.device.destroy_acceleration_structure(inner));

        self.bindless_descriptor_set.cleanup(&self.device);
        self.device.cleanup();
        self.instance.cleanup();
    }
}

unsafe impl Send for Context {}
unsafe impl Sync for Context {}
