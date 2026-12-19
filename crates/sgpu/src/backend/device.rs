use std::{
    mem::ManuallyDrop,
    sync::{Arc, Mutex},
};

use crate::{
    AccelerationStructureBuildSizes, BlasBuildSizesDescription, Buffer, BufferDescription, ComputePipeline, ImageDescription, ImageUsage, ImageViewDescription, MemoryType, SamplerDescription, TlasBuildSizesDescription,
    api::SgpuInititizationInfo,
    backend::{
        commands::{CommandPoolRing, Queue, Queues, ThreadCommandPools},
        context::Context,
        descriptors::{BindlessDescriptorSet, BindlessLimits, query_bindless_limits},
        instance::Instance,
        physical_device::PhysicalDevice,
        resources::{AllocationSource, InnerAccelerationStructure, InnerBuffer, InnerImage, InnerImageView},
    },
    commands::QueueType,
    pipeline::{RasterizationPipeline, RasterizationPipelineDescription, ShaderModule, SpecializationConstant},
};
use ash::{khr::acceleration_structure, vk};
use gpu_allocator::{
    AllocationSizes, AllocatorDebugSettings,
    vulkan::{AllocationCreateDesc, AllocationScheme, Allocator, AllocatorCreateDesc},
};
use smallvec::{SmallVec, smallvec};

pub(crate) struct Device {
    pub(crate) handle: ash::Device,
    pub(crate) physical_device: PhysicalDevice,
    pub(crate) allocator: ManuallyDrop<Mutex<Allocator>>,
    pub(crate) queue_families: SmallVec<[u32; 3]>,
    pub(crate) timestamp_period: f32,

    pub(crate) acceleration_structure_funcs: Option<acceleration_structure::Device>,
    pub(crate) as_scratch_alignment: u64, // this is 1 when rt is disabled
    pub(crate) pipeline_cache: Option<vk::PipelineCache>,
    pub(crate) bindless_limits: BindlessLimits,
}

struct SpecializationData {
    map_entries: Vec<vk::SpecializationMapEntry>,
    data: Vec<u8>,
}

fn build_specialization(constants: &[SpecializationConstant]) -> SpecializationData {
    let mut map_entries = Vec::with_capacity(constants.len());
    let mut data = Vec::with_capacity(constants.len() * std::mem::size_of::<u32>());

    for constant in constants {
        let (id, bytes) = match constant {
            SpecializationConstant::U32 { id, value } => (*id, value.to_ne_bytes()),
            SpecializationConstant::I32 { id, value } => (*id, value.to_ne_bytes()),
            SpecializationConstant::F32 { id, value } => (*id, value.to_ne_bytes()),
            SpecializationConstant::Bool { id, value } => (*id, (*value as u32).to_ne_bytes()),
        };

        map_entries.push(vk::SpecializationMapEntry {
            constant_id: id,
            offset: data.len() as u32,
            size: std::mem::size_of::<u32>(),
        });
        data.extend_from_slice(&bytes);
    }

    SpecializationData {
        map_entries,
        data,
    }
}

impl Device {
    pub(crate) fn new(sgpu_init_info: &SgpuInititizationInfo, instance: &Instance) -> Device {
        // Required device extensions (swapchain needed for presentation)
        let mut device_extensions = vec![
            ash::khr::swapchain::NAME.as_ptr(),
            ash::khr::synchronization2::NAME.as_ptr(),
            ash::khr::maintenance4::NAME.as_ptr(),
        ];

        if sgpu_init_info.ray_tracing {
            device_extensions.push(ash::khr::acceleration_structure::NAME.as_ptr());
            device_extensions.push(ash::khr::ray_tracing_pipeline::NAME.as_ptr());
            device_extensions.push(ash::khr::ray_query::NAME.as_ptr());
            device_extensions.push(ash::khr::deferred_host_operations::NAME.as_ptr());
        }

        if sgpu_init_info.atomic_float_operations {
            device_extensions.push(ash::ext::shader_atomic_float::NAME.as_ptr());
        }

        if sgpu_init_info.mesh_shaders {
            device_extensions.push(ash::ext::mesh_shader::NAME.as_ptr());
            device_extensions.push(ash::khr::shader_float_controls::NAME.as_ptr());
        }

        if sgpu_init_info.mesh_shaders | sgpu_init_info.ray_tracing {
            device_extensions.push(ash::khr::spirv_1_4::NAME.as_ptr());
        }

        let physical_device = {
            let dev = PhysicalDevice::select_physical_device(instance, &device_extensions);
            if dev.is_none() {
                panic!("Failed to find vulkan compatible device")
            }

            dev.unwrap()
        };
        let bindless_limits = query_bindless_limits(&instance.handle, physical_device.handle, sgpu_init_info.ray_tracing);

        // Null descriptors let the bindless set clear retired slots (for
        // example after a buffer or image is replaced on growth) without
        // writing invalid null handles when the feature is enabled.
        let mut robustness2_features = vk::PhysicalDeviceRobustness2FeaturesEXT::default().null_descriptor(true);
        let null_descriptor_supported = {
            let extension_supported = unsafe { instance.handle.enumerate_device_extension_properties(physical_device.handle) }.map(|properties| properties.iter().any(|property| unsafe { std::ffi::CStr::from_ptr(property.extension_name.as_ptr()) } == vk::EXT_ROBUSTNESS2_NAME)).unwrap_or(false);
            if extension_supported {
                let mut queried = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
                let mut query = vk::PhysicalDeviceFeatures2::default().push_next(&mut queried);
                unsafe { instance.handle.get_physical_device_features2(physical_device.handle, &mut query) };
                queried.null_descriptor == vk::TRUE
            } else {
                false
            }
        };
        if null_descriptor_supported {
            device_extensions.push(vk::EXT_ROBUSTNESS2_NAME.as_ptr());
        }

        let unique_families = physical_device.queue_families.get_familes();

        // Queue priorities (all same)
        let priorities = [1.0_f32];
        let queue_infos: Vec<_> = unique_families.iter().map(|&family| vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&priorities)).collect();

        // Existing common features
        let supported = unsafe { instance.handle.get_physical_device_features(physical_device.handle) };
        let features = vk::PhysicalDeviceFeatures::default()
            .shader_int64(true)
            .multi_draw_indirect(true)
            .sampler_anisotropy(true)
            .shader_storage_image_read_without_format(supported.shader_storage_image_read_without_format == vk::TRUE)
            .shader_storage_image_write_without_format(supported.shader_storage_image_write_without_format == vk::TRUE);
        let mut float_atomic_features = vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT::default().shader_buffer_float32_atomic_add(true);

        let mut dynamic_rendering_features = vk::PhysicalDeviceDynamicRenderingFeatures::default().dynamic_rendering(true);

        let mut sync2 = vk::PhysicalDeviceSynchronization2Features::default().synchronization2(true);
        let mut vk_features_11 = vk::PhysicalDeviceVulkan11Features::default().shader_draw_parameters(true).variable_pointers(true).variable_pointers_storage_buffer(true);

        let mut vk_features_12 = vk::PhysicalDeviceVulkan12Features::default()
            .draw_indirect_count(true)
            .buffer_device_address(true)
            .timeline_semaphore(true)
            .vulkan_memory_model(true)
            .vulkan_memory_model_device_scope(true)
            .descriptor_indexing(true)
            .shader_sampled_image_array_non_uniform_indexing(true)
            .shader_storage_buffer_array_non_uniform_indexing(true)
            .shader_storage_image_array_non_uniform_indexing(true)
            .descriptor_binding_partially_bound(true)
            .runtime_descriptor_array(true)
            .descriptor_binding_variable_descriptor_count(true)
            .descriptor_binding_sampled_image_update_after_bind(true)
            .descriptor_binding_storage_buffer_update_after_bind(true)
            .descriptor_binding_storage_image_update_after_bind(true)
            .descriptor_binding_storage_texel_buffer_update_after_bind(true)
            .descriptor_binding_uniform_buffer_update_after_bind(true)
            .descriptor_binding_uniform_texel_buffer_update_after_bind(true);

        // Ray tracing
        let mut accel_struct_features = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
        let mut rt_pipeline_features = vk::PhysicalDeviceRayTracingPipelineFeaturesKHR::default();
        let mut ray_query_features = vk::PhysicalDeviceRayQueryFeaturesKHR::default();

        if sgpu_init_info.ray_tracing {
            accel_struct_features = accel_struct_features.acceleration_structure(true).descriptor_binding_acceleration_structure_update_after_bind(true);
            rt_pipeline_features = rt_pipeline_features.ray_tracing_pipeline(true);
            ray_query_features = ray_query_features.ray_query(true);
        }

        // mesh shaders
        let mut mesh_shader_features = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();

        if sgpu_init_info.mesh_shaders {
            mesh_shader_features = mesh_shader_features.mesh_shader(true).task_shader(true);
        }

        let mut features2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut dynamic_rendering_features).push_next(&mut sync2).push_next(&mut vk_features_11).push_next(&mut vk_features_12).push_next(&mut mesh_shader_features).features(features);

        if sgpu_init_info.ray_tracing {
            features2 = features2.push_next(&mut accel_struct_features).push_next(&mut rt_pipeline_features).push_next(&mut ray_query_features);
        }

        if sgpu_init_info.atomic_float_operations {
            features2 = features2.push_next(&mut float_atomic_features);
        }

        if null_descriptor_supported {
            features2 = features2.push_next(&mut robustness2_features);
        }

        let create_info = vk::DeviceCreateInfo::default().queue_create_infos(&queue_infos).enabled_extension_names(&device_extensions).push_next(&mut features2);

        let dev = unsafe { instance.handle.create_device(physical_device.handle, &create_info, None).expect("Failed to create logical device") };

        let allocator = Allocator::new(&AllocatorCreateDesc {
            instance: instance.handle.clone(),
            device: dev.clone(),
            physical_device: physical_device.handle,
            debug_settings: AllocatorDebugSettings::default(),
            buffer_device_address: true,
            allocation_sizes: AllocationSizes::default(),
        })
        .expect("Failed to create allocator");

        let timestamp_period = unsafe { instance.handle.get_physical_device_properties(physical_device.handle) }.limits.timestamp_period;

        let acceleration_structure_funcs = sgpu_init_info.ray_tracing.then(|| acceleration_structure::Device::new(&instance.handle, &dev));

        let as_scratch_alignment = if sgpu_init_info.ray_tracing {
            let mut as_properties = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
            let mut properties2 = vk::PhysicalDeviceProperties2::default().push_next(&mut as_properties);
            unsafe { instance.handle.get_physical_device_properties2(physical_device.handle, &mut properties2) };
            (as_properties.min_acceleration_structure_scratch_offset_alignment as u64).max(1)
        } else {
            1
        };

        let pipeline_cache = if sgpu_init_info.enable_pipeline_cache {
            unsafe { dev.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None).ok() }
        } else {
            None
        };

        Device {
            queue_families: unique_families,
            handle: dev,
            allocator: ManuallyDrop::new(Mutex::new(allocator)),
            physical_device,
            timestamp_period,
            acceleration_structure_funcs,
            as_scratch_alignment,
            pipeline_cache,
            bindless_limits,
        }
    }

    /// The queue family each logical queue type maps to, in `Graphics,
    /// Compute, Transfer` order. Aliased types share one family.
    fn queue_families_by_type(&self) -> [Option<u32>; 3] {
        let qf = &self.physical_device.queue_families;
        [
            qf.graphics,
            qf.compute,
            qf.transfer,
        ]
    }

    pub(crate) fn get_queues(&self) -> Queues {
        // Graphics, Compute, Transfer
        let mut queue_type_to_queue: [usize; 3] = [0; 3];
        let mut families: SmallVec<[u32; 3]> = smallvec![];
        let mut queues: SmallVec<[Queue; 3]> = smallvec![];

        let create_queue = |family: u32, queue_type: QueueType| unsafe {
            let create_semaphore = || {
                let mut type_info = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);

                let create_info = vk::SemaphoreCreateInfo::default().push_next(&mut type_info);

                self.handle.create_semaphore(&create_info, None).expect("Failed to create timeline semaphore")
            };

            Queue {
                queue: self.handle.get_device_queue(family, 0),
                queue_type,
                semaphore: create_semaphore(),
                cpu_signaled_value: Mutex::new(0),
                queue_lock: Mutex::new(()),
            }
        };

        for (ty, family) in self.queue_families_by_type().into_iter().enumerate() {
            let Some(family) = family else {
                continue;
            };
            if let Some(index) = families.iter().position(|&existing| existing == family) {
                queue_type_to_queue[ty] = index;
                continue;
            }
            let index = queues.len();
            families.push(family);
            queues.push(create_queue(family, QueueType::QUEUE_TYPES[ty]));
            queue_type_to_queue[ty] = index;
        }

        Queues {
            queue_type_to_queue,
            queues,
        }
    }

    pub(crate) fn create_thread_command_pools(&self, ctx: &'static Context) -> ThreadCommandPools {
        // Graphics, Compute, Transfer
        let mut queue_type_to_queue: [usize; 3] = [0; 3];
        let mut rings: SmallVec<[CommandPoolRing; 3]> = smallvec![];
        let mut families: SmallVec<[u32; 3]> = smallvec![];

        for (ty, family) in self.queue_families_by_type().into_iter().enumerate() {
            let Some(family) = family else {
                continue;
            };
            if let Some(index) = families.iter().position(|&existing| existing == family) {
                queue_type_to_queue[ty] = index;
                continue;
            }
            let index = rings.len();
            families.push(family);
            rings.push(CommandPoolRing::new(QueueType::QUEUE_TYPES[ty], family, 3, ctx));
            queue_type_to_queue[ty] = index;
        }

        ThreadCommandPools {
            queue_type_to_queue,
            rings,
        }
    }

    fn buffer_create_info(&self, desc: &BufferDescription) -> vk::BufferCreateInfo<'_> {
        let (sharing_mode, families): (_, &[u32]) = if self.queue_families.len() > 1 {
            (vk::SharingMode::CONCURRENT, &self.queue_families)
        } else {
            (vk::SharingMode::EXCLUSIVE, &[])
        };

        vk::BufferCreateInfo::default().usage(desc.usage.to_vk() | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS).size(desc.size).sharing_mode(sharing_mode).queue_family_indices(families)
    }

    pub(crate) fn create_buffer(&self, desc: &BufferDescription) -> InnerBuffer {
        let buffer = unsafe {
            let buffer_create_info = self.buffer_create_info(desc);
            self.handle.create_buffer(&buffer_create_info, None).expect("Failed to create buffer ")
        };
        let memory_requirements = unsafe { self.handle.get_buffer_memory_requirements(buffer) };

        let allocation_create_info = AllocationCreateDesc {
            name: "o",
            requirements: memory_requirements,
            location: desc.memory_type.to_vk(),
            linear: true,
            allocation_scheme: AllocationScheme::GpuAllocatorManaged,
        };

        let allocation = { self.allocator.lock().unwrap().allocate(&allocation_create_info).expect("Failed to allocate memory on device") };

        unsafe {
            self.handle.bind_buffer_memory(buffer, allocation.memory(), allocation.offset()).expect("Failed to bind buffer memory");
        }

        let buffer_address = unsafe { self.handle.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) };

        let mapper_ptr = match desc.memory_type {
            MemoryType::HostVisible | MemoryType::PreferHost => Some(allocation.mapped_ptr().unwrap().as_ptr() as *mut u8),
            _ => None,
        };

        InnerBuffer {
            buffer,
            size: desc.size,
            mapped_ptr: mapper_ptr,
            allocation: AllocationSource::Dedicated(allocation),
            device_address: buffer_address,
        }
    }

    pub(crate) fn destroy_buffer(&self, buffer: InnerBuffer) {
        unsafe {
            self.handle.destroy_buffer(buffer.buffer, None);
        }

        match buffer.allocation {
            AllocationSource::Dedicated(allocation) => {
                self.allocator.lock().unwrap().free(allocation).expect("Failed to free buffer");
            }
            AllocationSource::Aliased(allocation) => {
                if let Ok(allocation) = Arc::try_unwrap(allocation) {
                    self.allocator.lock().unwrap().free(allocation).expect("Failed to free aliased heap");
                }
            }
        }
    }

    fn image_create_info(&self, desc: &ImageDescription, alias: bool) -> vk::ImageCreateInfo<'_> {
        let (sharing_mode, families): (_, &[u32]) = if self.queue_families.len() > 1 {
            (vk::SharingMode::CONCURRENT, &self.queue_families)
        } else {
            (vk::SharingMode::EXCLUSIVE, &[])
        };

        let mut create_flags = desc.create_flags.to_vk();
        if alias {
            create_flags |= vk::ImageCreateFlags::ALIAS;
        }

        vk::ImageCreateInfo::default()
            .flags(create_flags)
            .usage(desc.usage.to_vk())
            .extent(desc.extent.to_vk())
            .format(desc.format.to_vk())
            .array_layers(desc.array_layers)
            .mip_levels(desc.mip_levels)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .image_type(desc.image_type.to_vk())
            .samples(desc.samples.to_vk())
            .tiling(vk::ImageTiling::OPTIMAL)
            .sharing_mode(sharing_mode)
            .queue_family_indices(families)
    }

    pub(crate) fn create_image(&self, desc: &ImageDescription) -> InnerImage {
        let image = unsafe {
            let image_create_info = self.image_create_info(desc, false);
            self.handle.create_image(&image_create_info, None).expect("Failed to create Image")
        };

        let memory_requirements = unsafe { self.handle.get_image_memory_requirements(image) };

        let allocation_create_info = AllocationCreateDesc {
            name: "o",
            requirements: memory_requirements,
            location: desc.memory_type.to_vk(),
            linear: false,
            allocation_scheme: AllocationScheme::GpuAllocatorManaged,
        };

        let allocation = self.allocator.lock().unwrap().allocate(&allocation_create_info).expect("Failed to allocate memory on device");

        unsafe {
            self.handle.bind_image_memory(image, allocation.memory(), allocation.offset()).expect("Failed to bind image memory");
        }

        InnerImage {
            image,
            allocation: AllocationSource::Dedicated(allocation),
            format: desc.format.to_vk(),
            usage: desc.usage,
        }
    }

    pub(crate) fn create_image_view(&self, image: &InnerImage, desc: &ImageViewDescription, usage: ImageUsage) -> InnerImageView {
        let subresources = desc.subresources.resolved_for(image.format);

        let image_view_create_info = vk::ImageViewCreateInfo::default()
            .image(image.image)
            .view_type(desc.view_type.to_vk())
            .format(image.format)
            .components(vk::ComponentMapping {
                r: vk::ComponentSwizzle::IDENTITY,
                g: vk::ComponentSwizzle::IDENTITY,
                b: vk::ComponentSwizzle::IDENTITY,
                a: vk::ComponentSwizzle::IDENTITY,
            })
            .subresource_range(subresources.to_vk_subresource_range());

        let view = unsafe { self.handle.create_image_view(&image_view_create_info, None).expect("Failed to create Image view") };

        InnerImageView {
            view,
            image: image.image,
            subresources: subresources.to_vk_subresource_range(),
            usage,
        }
    }

    pub(crate) fn destroy_image_view(&self, image_view: InnerImageView) {
        unsafe {
            self.handle.destroy_image_view(image_view.view, None);
        }
    }

    pub(crate) fn destroy_image(&self, image: InnerImage) {
        unsafe {
            self.handle.destroy_image(image.image, None);
        }

        match image.allocation {
            AllocationSource::Dedicated(allocation) => {
                self.allocator.lock().unwrap().free(allocation).expect("Failed to free buffer");
            }
            AllocationSource::Aliased(allocation) => {
                if let Ok(allocation) = Arc::try_unwrap(allocation) {
                    self.allocator.lock().unwrap().free(allocation).expect("Failed to free aliased heap");
                }
            }
        }
    }

    pub(crate) fn image_requirements(&self, desc: &ImageDescription, aliased: bool) -> vk::MemoryRequirements {
        let create_info = self.image_create_info(desc, aliased);
        let info = vk::DeviceImageMemoryRequirements::default().create_info(&create_info);
        let mut requirements = vk::MemoryRequirements2::default();
        unsafe { self.handle.get_device_image_memory_requirements(&info, &mut requirements) };
        requirements.memory_requirements
    }

    pub(crate) fn buffer_requirements(&self, desc: &BufferDescription) -> vk::MemoryRequirements {
        let buffer_create_info = self.buffer_create_info(desc);
        let info = vk::DeviceBufferMemoryRequirements::default().create_info(&buffer_create_info);
        let mut requirements = vk::MemoryRequirements2::default();
        unsafe { self.handle.get_device_buffer_memory_requirements(&info, &mut requirements) };
        requirements.memory_requirements
    }

    pub(crate) fn create_pooled_image(&self, desc: &ImageDescription, allocation: Arc<gpu_allocator::vulkan::Allocation>, offset: u64, aliased: bool) -> InnerImage {
        let image = unsafe {
            let image_create_info = self.image_create_info(desc, aliased);
            self.handle.create_image(&image_create_info, None).expect("Failed to create Image")
        };

        let requirements = unsafe { self.handle.get_image_memory_requirements(image) };

        assert_eq!(offset % requirements.alignment, 0, "pooled image offset {offset} violates this image's alignment {}", requirements.alignment);
        assert!(offset + requirements.size <= allocation.size(), "pooled image outgrows its heap: schedule and requirements disagree");

        unsafe {
            self.handle.bind_image_memory(image, allocation.memory(), allocation.offset() + offset).expect("Failed to bind image memory");
        }

        InnerImage {
            image,
            allocation: AllocationSource::Aliased(allocation),
            format: desc.format.to_vk(),
            usage: desc.usage,
        }
    }

    pub(crate) fn create_pooled_buffer(&self, desc: &BufferDescription, allocation: Arc<gpu_allocator::vulkan::Allocation>, offset: u64) -> InnerBuffer {
        let buffer = unsafe {
            let buffer_create_info = self.buffer_create_info(desc);
            self.handle.create_buffer(&buffer_create_info, None).expect("Failed to create buffer ")
        };

        let requirements = unsafe { self.handle.get_buffer_memory_requirements(buffer) };

        assert_eq!(offset % requirements.alignment, 0, "pooled buffer offset {offset} violates this buffer's alignment {}", requirements.alignment);
        assert!(offset + requirements.size <= allocation.size(), "pooled buffer outgrows its heap: schedule and requirements disagree");

        unsafe {
            self.handle.bind_buffer_memory(buffer, allocation.memory(), allocation.offset() + offset).expect("Failed to bind buffer memory");
        }

        let buffer_address = unsafe { self.handle.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) };

        let mapped_ptr = match desc.memory_type {
            MemoryType::HostVisible | MemoryType::PreferHost => allocation.mapped_ptr().map(|ptr| unsafe { ptr.as_ptr().add(offset as usize) as *mut u8 }),
            _ => None,
        };

        InnerBuffer {
            buffer,
            size: desc.size,
            mapped_ptr,
            allocation: AllocationSource::Aliased(allocation),
            device_address: buffer_address,
        }
    }

    pub(crate) fn create_sampler(&self, desc: &SamplerDescription) -> vk::Sampler {
        let create_info = vk::SamplerCreateInfo::default()
            .mag_filter(desc.filter.to_vk())
            .min_filter(desc.filter.to_vk())
            .mipmap_mode(desc.mipmap_mode.to_vk_mipmap())
            .address_mode_u(desc.address_mode_u.to_vk())
            .address_mode_v(desc.address_mode_v.to_vk())
            .address_mode_w(desc.address_mode_w.to_vk())
            .min_lod(desc.lod_min)
            .max_lod(desc.lod_max);

        unsafe { self.handle.create_sampler(&create_info, None).expect("Failed to create Sampler") }
    }

    pub(crate) fn destroy_sampler(&self, sampler: vk::Sampler) {
        unsafe {
            self.handle.destroy_sampler(sampler, None);
        }
    }

    pub(crate) fn destroy_pipeline(&self, pipeline: vk::Pipeline) {
        unsafe {
            self.handle.destroy_pipeline(pipeline, None);
        }
    }

    #[inline]
    pub(crate) fn create_command_pool(&self, queue_family_index: u32) -> vk::CommandPool {
        unsafe { self.handle.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(queue_family_index).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None).expect("Failed to create command pool") }
    }

    #[inline]
    pub(crate) fn destroy_command_pool(&self, pool: vk::CommandPool) {
        unsafe {
            if pool != vk::CommandPool::null() {
                self.handle.destroy_command_pool(pool, None);
            }
        }
    }

    pub(crate) fn create_query_pool(&self, query_count: u32) -> vk::QueryPool {
        let create_info = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(query_count);
        unsafe { self.handle.create_query_pool(&create_info, None).expect("Failed to create query pool") }
    }

    pub(crate) fn destroy_query_pool(&self, pool: vk::QueryPool) {
        unsafe {
            self.handle.destroy_query_pool(pool, None);
        }
    }

    /// Non-blocking query read. Returns `VK_NOT_READY` while the results are
    /// not available yet.
    pub(crate) fn get_query_results_u64(&self, pool: vk::QueryPool, first_query: u32, data: &mut [u64]) -> Result<(), vk::Result> {
        let flags = vk::QueryResultFlags::TYPE_64;
        unsafe { self.handle.get_query_pool_results(pool, first_query, data, flags) }
    }

    pub(crate) fn create_raster_pipeline(&self, layout: &BindlessDescriptorSet, desc: &RasterizationPipelineDescription) -> RasterizationPipeline {
        assert!(!desc.vertex.spirv.is_empty(), "vertex shader SPIR-V is empty");
        assert!(!desc.fragment.spirv.is_empty(), "fragment shader SPIR-V is empty");

        let vert_entry = std::ffi::CString::new(desc.vertex.entry).expect("vertex entry point name contains a null byte");
        let frag_entry = std::ffi::CString::new(desc.fragment.entry).expect("fragment entry point name contains a null byte");

        let vert = self.create_shader_module(desc.vertex.spirv);
        let frag = self.create_shader_module(desc.fragment.spirv);

        let vert_spec = build_specialization(desc.vertex.specialization_constants);
        let frag_spec = build_specialization(desc.fragment.specialization_constants);
        let vert_spec_info = vk::SpecializationInfo::default().map_entries(&vert_spec.map_entries).data(&vert_spec.data);
        let frag_spec_info = vk::SpecializationInfo::default().map_entries(&frag_spec.map_entries).data(&frag_spec.data);

        let stages = [
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vert).name(&vert_entry).specialization_info(&vert_spec_info),
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(frag).name(&frag_entry).specialization_info(&frag_spec_info),
        ];

        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();

        let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(desc.topology.to_vk()).primitive_restart_enable(false);

        let rasterization = vk::PipelineRasterizationStateCreateInfo::default().depth_clamp_enable(false).rasterizer_discard_enable(false).polygon_mode(desc.polygon_mode.to_vk()).cull_mode(desc.cull_mode.to_vk()).front_face(desc.front_face.to_vk()).depth_bias_enable(false).line_width(1.0);

        let multisample = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1).sample_shading_enable(false);

        let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(desc.depth_stencil.depth_test)
            .depth_write_enable(desc.depth_stencil.depth_write)
            .depth_compare_op(desc.depth_stencil.depth_compare.to_vk())
            .depth_bounds_test_enable(false)
            .stencil_test_enable(desc.depth_stencil.stencil_test);

        let blend_attachments: Vec<vk::PipelineColorBlendAttachmentState> = desc.outputs.color.iter().map(|_| desc.blend_mode.to_vk_attachment()).collect();

        let blend = vk::PipelineColorBlendStateCreateInfo::default().logic_op_enable(false).attachments(&blend_attachments);

        let dynamic_states = [
            vk::DynamicState::VIEWPORT,
            vk::DynamicState::SCISSOR,
        ];
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

        let viewport_state = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);

        let color_formats: Vec<vk::Format> = desc.outputs.color.iter().map(|f| f.to_vk()).collect();

        let depth_format = desc.outputs.depth.map(|f| f.to_vk()).unwrap_or(vk::Format::UNDEFINED);

        let stencil_format = desc.outputs.stencil.map(|f| f.to_vk()).unwrap_or(vk::Format::UNDEFINED);

        let mut rendering_info = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&color_formats).depth_attachment_format(depth_format).stencil_attachment_format(stencil_format);

        let create_info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport_state)
            .rasterization_state(&rasterization)
            .multisample_state(&multisample)
            .depth_stencil_state(&depth_stencil)
            .color_blend_state(&blend)
            .dynamic_state(&dynamic)
            .layout(layout.pipeline_layout)
            .push_next(&mut rendering_info);

        let cache = self.pipeline_cache.unwrap_or(vk::PipelineCache::null());
        let handle = unsafe { self.handle.create_graphics_pipelines(cache, std::slice::from_ref(&create_info), None).expect("raster pipeline creation failed")[0] };

        unsafe {
            self.handle.destroy_shader_module(vert, None);
            self.handle.destroy_shader_module(frag, None);
        }

        RasterizationPipeline { handle }
    }

    fn create_shader_module(&self, spirv: &[u8]) -> vk::ShaderModule {
        assert!(spirv.len().is_multiple_of(4), "SPIR-V must be 4-byte aligned");

        let words: Vec<u32> = spirv.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
        unsafe { self.handle.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None).expect("shader module creation failed") }
    }

    #[inline]
    pub(crate) fn wait_idle(&self) {
        unsafe {
            self.handle.device_wait_idle().unwrap();
        }
    }

    pub(crate) fn create_compute_pipeline(&self, layout: &BindlessDescriptorSet, module: &ShaderModule) -> ComputePipeline {
        assert!(!module.spirv.is_empty(), "compute shader SPIR-V is empty");

        let entry = std::ffi::CString::new(module.entry).expect("compute entry point name contains a null byte");
        let shader = self.create_shader_module(module.spirv);

        let spec = build_specialization(module.specialization_constants);
        let spec_info = vk::SpecializationInfo::default().map_entries(&spec.map_entries).data(&spec.data);

        let shader_stage_info = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(shader).name(&entry).specialization_info(&spec_info);

        let pipeline_info = [vk::ComputePipelineCreateInfo::default().layout(layout.pipeline_layout).stage(shader_stage_info)];

        let cache = self.pipeline_cache.unwrap_or(vk::PipelineCache::null());
        let pipeline = unsafe { self.handle.create_compute_pipelines(cache, &pipeline_info, None).expect("Failed to create compute pipeline") }[0];

        unsafe {
            self.handle.destroy_shader_module(shader, None);
        }

        ComputePipeline {
            handle: pipeline,
        }
    }

    pub(crate) fn wait_queue(&self, queue: &Queue, value: u64) {
        unsafe {
            self.handle.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&[queue.semaphore]).values(&[value]), u64::MAX).expect("Failed to wait on Semaphore");
        }
    }

    /// Serialized pipeline-cache blob, or `None` when the cache is disabled.
    pub(crate) fn pipeline_cache_data(&self) -> Option<Vec<u8>> {
        let cache = self.pipeline_cache?;
        unsafe {
            let mut size = 0usize;
            let mut result = (self.handle.fp_v1_0().get_pipeline_cache_data)(self.handle.handle(), cache, &mut size, std::ptr::null_mut());
            if result != vk::Result::SUCCESS {
                return None;
            }
            let mut data = vec![0u8; size];
            result = (self.handle.fp_v1_0().get_pipeline_cache_data)(self.handle.handle(), cache, &mut size, data.as_mut_ptr().cast());
            if result != vk::Result::SUCCESS {
                return None;
            }
            data.truncate(size);
            Some(data)
        }
    }

    /// Merge a serialized pipeline cache produced by a previous run.
    pub(crate) fn merge_pipeline_cache_data(&self, data: &[u8]) -> Result<(), vk::Result> {
        let Some(cache) = self.pipeline_cache else {
            return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
        };
        if data.is_empty() {
            return Ok(());
        }
        let create_info = vk::PipelineCacheCreateInfo::default().initial_data(data);
        let other = unsafe { self.handle.create_pipeline_cache(&create_info, None)? };
        let result = unsafe { self.handle.merge_pipeline_caches(cache, &[other]) };
        unsafe { self.handle.destroy_pipeline_cache(other, None) };
        result
    }

    pub(crate) fn cleanup(&mut self) {
        unsafe {
            if let Some(cache) = self.pipeline_cache.take() {
                self.handle.destroy_pipeline_cache(cache, None);
            }
            ManuallyDrop::drop(&mut self.allocator);
            self.handle.destroy_device(None);
        }
    }
}

impl Device {
    pub(crate) fn blas_build_sizes(&self, desc: &BlasBuildSizesDescription) -> AccelerationStructureBuildSizes {
        let (geometries, primitive_counts) = desc.to_vk();

        let build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default().ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL).flags(desc.flags.to_vk()).mode(vk::BuildAccelerationStructureModeKHR::BUILD).geometries(&geometries);

        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();

        unsafe {
            self.acceleration_structure_funcs.as_ref().expect("Ray tracing must be enabled for Acceleration Structures").get_acceleration_structure_build_sizes(vk::AccelerationStructureBuildTypeKHR::DEVICE, &build_info, &primitive_counts, &mut sizes);
        }

        AccelerationStructureBuildSizes::from_vk(sizes, self.as_scratch_alignment)
    }

    pub(crate) fn tlas_build_sizes(&self, desc: &TlasBuildSizesDescription) -> AccelerationStructureBuildSizes {
        let geometry = vk::AccelerationStructureGeometryKHR::default().geometry_type(vk::GeometryTypeKHR::INSTANCES).geometry(vk::AccelerationStructureGeometryDataKHR {
            instances: vk::AccelerationStructureGeometryInstancesDataKHR::default().array_of_pointers(false),
        });

        let geometries = [geometry];
        let primitive_counts = [desc.max_instances];

        let build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default().ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL).flags(desc.flags.to_vk()).mode(vk::BuildAccelerationStructureModeKHR::BUILD).geometries(&geometries);

        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();

        unsafe {
            self.acceleration_structure_funcs.as_ref().expect("Ray tracing must be enabled for Acceleration Structures").get_acceleration_structure_build_sizes(vk::AccelerationStructureBuildTypeKHR::DEVICE, &build_info, &primitive_counts, &mut sizes);
        }

        AccelerationStructureBuildSizes::from_vk(sizes, self.as_scratch_alignment)
    }

    pub(crate) fn create_acceleration_structure(&self, size: u64, offset: u64, buffer: Buffer, ty: vk::AccelerationStructureTypeKHR) -> (vk::AccelerationStructureKHR, u64) {
        assert!(size > 0, "acceleration structure size must be > 0");

        let create_info = vk::AccelerationStructureCreateInfoKHR::default().buffer(buffer.raw).offset(offset).size(size).ty(ty);

        let accel = unsafe { self.acceleration_structure_funcs.as_ref().expect("Ray tracing must be enabled for Acceleration structures").create_acceleration_structure(&create_info, None).expect("Failed to create acceleration structure") };
        let device_address = unsafe { self.acceleration_structure_funcs.as_ref().expect("Ray tracing must be enabled for Acceleration structures").get_acceleration_structure_device_address(&vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(accel)) };

        (accel, device_address)
    }

    pub(crate) fn destroy_acceleration_structure(&self, accel: InnerAccelerationStructure) {
        unsafe { self.acceleration_structure_funcs.as_ref().expect("Ray tracing must be enabled for Acceleration structures").destroy_acceleration_structure(accel.accel, None) };
    }

    pub(crate) fn tlas_geometry_vk<'a>(instance_buffer_address: u64, instance_count: u32) -> (vk::AccelerationStructureGeometryKHR<'a>, vk::AccelerationStructureBuildRangeInfoKHR) {
        let instances = vk::AccelerationStructureGeometryInstancesDataKHR::default().array_of_pointers(false).data(vk::DeviceOrHostAddressConstKHR {
            device_address: instance_buffer_address,
        });

        let geometry = vk::AccelerationStructureGeometryKHR::default().geometry_type(vk::GeometryTypeKHR::INSTANCES).geometry(vk::AccelerationStructureGeometryDataKHR { instances }).flags(vk::GeometryFlagsKHR::empty());

        (geometry, vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(instance_count))
    }
}

unsafe impl Send for Device {}
unsafe impl Sync for Device {}
