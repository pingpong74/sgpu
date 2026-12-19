use super::device::Device;
use crate::ImageUsage;
use ash::vk;
use sgpu_shaders::ACCELERATION_STRUCTURE_BINDING;
use std::sync::Mutex;

#[derive(Clone, Copy, Debug)]
pub(crate) struct BindlessLimits {
    pub(crate) max_sampled_images: u32,
    pub(crate) max_storage_images: u32,
    pub(crate) max_buffers: u32,
    pub(crate) max_samplers: u32,
    pub(crate) max_acceleration_structures: u32,
}

pub(crate) fn query_bindless_limits(instance: &ash::Instance, physical_device: vk::PhysicalDevice, ray_tracing: bool) -> BindlessLimits {
    let mut indexing = vk::PhysicalDeviceDescriptorIndexingProperties::default();
    let mut acceleration_structures = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
    let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut indexing);
    if ray_tracing {
        properties = properties.push_next(&mut acceleration_structures);
    }
    unsafe { instance.get_physical_device_properties2(physical_device, &mut properties) };

    let mut capacities = [
        indexing.max_per_stage_descriptor_update_after_bind_sampled_images.min(indexing.max_descriptor_set_update_after_bind_sampled_images),
        indexing.max_per_stage_descriptor_update_after_bind_storage_images.min(indexing.max_descriptor_set_update_after_bind_storage_images),
        indexing.max_per_stage_descriptor_update_after_bind_storage_buffers.min(indexing.max_descriptor_set_update_after_bind_storage_buffers),
        indexing.max_per_stage_descriptor_update_after_bind_samplers.min(indexing.max_descriptor_set_update_after_bind_samplers),
        if ray_tracing {
            acceleration_structures.max_per_stage_descriptor_update_after_bind_acceleration_structures.min(acceleration_structures.max_descriptor_set_update_after_bind_acceleration_structures)
        } else {
            0
        },
    ];
    let active = [
        true,
        true,
        true,
        true,
        ray_tracing,
    ];
    let aggregate = u64::from(indexing.max_update_after_bind_descriptors_in_all_pools).min(u64::from(indexing.max_per_stage_update_after_bind_resources));
    let total: u64 = capacities.iter().zip(active).filter(|&(_, active)| active).map(|(&capacity, _)| u64::from(capacity)).sum();
    let active_count = active.iter().filter(|&&active| active).count() as u64;

    if total > aggregate {
        assert!(aggregate >= active_count, "device update-after-bind descriptor budget {aggregate} is too small for {active_count} bindless arrays");
        let share = (aggregate / active_count) as u32;
        for (capacity, active) in capacities.iter_mut().zip(active) {
            if active {
                assert!(*capacity > 0, "device reports zero capacity for an active bindless array");
                *capacity = (*capacity).min(share);
            }
        }
    }
    for (capacity, active) in capacities.iter().zip(active) {
        if active {
            assert!(*capacity > 0, "device reports zero capacity for an active bindless array");
        }
    }

    let [
        max_sampled_images,
        max_storage_images,
        max_buffers,
        max_samplers,
        max_acceleration_structures,
    ] = capacities;
    BindlessLimits {
        max_sampled_images,
        max_storage_images,
        max_buffers,
        max_samplers,
        max_acceleration_structures,
    }
}

pub const BINDLESS_SET: u32 = 0;
pub const SAMPLED_IMAGE_BINDING: u32 = 0;
pub const STORAGE_IMAGE_BINDING: u32 = 1;
pub const BINDLESS_BUFFER_BINDING: u32 = 2;
pub const SAMPLER_BINDING: u32 = 3;
pub const PUSH_CONSTANT_SIZE: u32 = 256;

#[derive(Default)]
struct SlotAllocator {
    limit: u32,
    next: u32,
    free: Vec<u32>,
}

impl SlotAllocator {
    fn new(limit: u32) -> Self {
        Self {
            limit,
            next: 0,
            free: Vec::new(),
        }
    }

    fn alloc(&mut self, what: &str) -> u32 {
        if let Some(index) = self.free.pop() {
            return index;
        }
        assert!(self.next < self.limit, "bindless {what} descriptor capacity {} exhausted", self.limit);
        let index = self.next;
        self.next += 1;
        index
    }

    fn release(&mut self, index: u32) {
        debug_assert!(index < self.next, "releasing unallocated descriptor slot {index}");
        self.free.push(index);
    }
}

struct DescriptorSlots {
    sampled: SlotAllocator,
    storage: SlotAllocator,
    buffers: SlotAllocator,
    samplers: SlotAllocator,
    acceleration_structures: SlotAllocator,
}

impl DescriptorSlots {
    fn new(limits: BindlessLimits) -> Self {
        Self {
            sampled: SlotAllocator::new(limits.max_sampled_images),
            storage: SlotAllocator::new(limits.max_storage_images),
            buffers: SlotAllocator::new(limits.max_buffers),
            samplers: SlotAllocator::new(limits.max_samplers),
            acceleration_structures: SlotAllocator::new(limits.max_acceleration_structures),
        }
    }
}

pub(crate) struct BindlessDescriptorSet {
    pub(crate) layout: vk::DescriptorSetLayout,
    pub(crate) pool: vk::DescriptorPool,
    pub(crate) set: vk::DescriptorSet,
    pub(crate) pipeline_layout: vk::PipelineLayout,
    pub(crate) limits: BindlessLimits,
    slots: Mutex<DescriptorSlots>,
}

impl BindlessDescriptorSet {
    pub(crate) fn new(device: &Device, limits: BindlessLimits) -> BindlessDescriptorSet {
        assert!(limits.max_sampled_images > 0, "bindless sampled image limit must be > 0");
        assert!(limits.max_storage_images > 0, "bindless storage image limit must be > 0");
        assert!(limits.max_buffers > 0, "bindless buffer limit must be > 0");
        assert!(limits.max_samplers > 0, "bindless sampler limit must be > 0");

        let mut flags = vec![vk::DescriptorBindingFlags::PARTIALLY_BOUND | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND; 4];

        let mut bindings = vec![
            vk::DescriptorSetLayoutBinding::default().binding(SAMPLED_IMAGE_BINDING).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).descriptor_count(limits.max_sampled_images).stage_flags(vk::ShaderStageFlags::ALL),
            vk::DescriptorSetLayoutBinding::default().binding(STORAGE_IMAGE_BINDING).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).descriptor_count(limits.max_storage_images).stage_flags(vk::ShaderStageFlags::ALL),
            vk::DescriptorSetLayoutBinding::default().binding(BINDLESS_BUFFER_BINDING).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(limits.max_buffers).stage_flags(vk::ShaderStageFlags::ALL),
            vk::DescriptorSetLayoutBinding::default().binding(SAMPLER_BINDING).descriptor_type(vk::DescriptorType::SAMPLER).descriptor_count(limits.max_samplers).stage_flags(vk::ShaderStageFlags::ALL),
        ];

        let mut pool_sizes = vec![
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLED_IMAGE,
                descriptor_count: limits.max_sampled_images,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_IMAGE,
                descriptor_count: limits.max_storage_images,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: limits.max_buffers,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLER,
                descriptor_count: limits.max_samplers,
            },
        ];

        if device.acceleration_structure_funcs.is_some() && limits.max_acceleration_structures > 0 {
            flags.push(vk::DescriptorBindingFlags::PARTIALLY_BOUND | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND);
            bindings.push(vk::DescriptorSetLayoutBinding::default().binding(ACCELERATION_STRUCTURE_BINDING).descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR).descriptor_count(limits.max_acceleration_structures).stage_flags(vk::ShaderStageFlags::ALL));
            pool_sizes.push(vk::DescriptorPoolSize {
                ty: vk::DescriptorType::ACCELERATION_STRUCTURE_KHR,
                descriptor_count: limits.max_acceleration_structures,
            });
        }

        let mut binding_flags = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);

        let layout = unsafe { device.handle.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings).flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL).push_next(&mut binding_flags), None).expect("bindless layout creation failed") };

        let pool = unsafe { device.handle.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().pool_sizes(&pool_sizes).max_sets(1).flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND), None).expect("bindless pool creation failed") };

        let set = unsafe { device.handle.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(std::slice::from_ref(&layout))).expect("bindless set allocation failed")[0] };

        let push_range = vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::ALL,
            offset: 0,
            size: PUSH_CONSTANT_SIZE,
        };

        let pipeline_layout = unsafe { device.handle.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&[layout]).push_constant_ranges(&[push_range]), None).unwrap() };

        BindlessDescriptorSet {
            layout,
            pool,
            set,
            pipeline_layout,
            limits,
            slots: Mutex::new(DescriptorSlots::new(limits)),
        }
    }

    #[inline]
    fn check_index(index: u32, limit: u32, what: &str) {
        assert!(index < limit, "bindless {what} descriptor index {index} exceeds capacity {limit}");
    }

    fn write_buffer(&self, device: &Device, buffer: vk::Buffer, index: u32) {
        Self::check_index(index, self.limits.max_buffers, "buffer");
        let buffer_info = [
            vk::DescriptorBufferInfo {
                buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
        ];

        let write_info = [vk::WriteDescriptorSet::default().buffer_info(&buffer_info).dst_set(self.set).dst_binding(BINDLESS_BUFFER_BINDING).dst_array_element(index).descriptor_count(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER)];

        unsafe {
            device.handle.update_descriptor_sets(&write_info, &[]);
        }
    }

    fn clear_buffer(&self, device: &Device, index: u32) {
        self.write_buffer(device, vk::Buffer::null(), index);
    }

    pub(crate) fn allocate_buffer_descriptor(&self, device: &Device, buffer: vk::Buffer) -> u32 {
        let mut slots = self.slots.lock().unwrap();
        let index = slots.buffers.alloc("buffer");
        self.write_buffer(device, buffer, index);
        index
    }

    pub(crate) fn release_buffer_descriptor(&self, device: &Device, index: u32) {
        let mut slots = self.slots.lock().unwrap();
        self.clear_buffer(device, index);
        slots.buffers.release(index);
    }

    fn write_sampler(&self, device: &Device, sampler: vk::Sampler, index: u32) {
        Self::check_index(index, self.limits.max_samplers, "sampler");
        let sampler_info = [
            vk::DescriptorImageInfo {
                sampler,
                image_view: vk::ImageView::null(),
                image_layout: vk::ImageLayout::UNDEFINED,
            },
        ];

        let write_info = [vk::WriteDescriptorSet::default().image_info(&sampler_info).dst_set(self.set).dst_binding(SAMPLER_BINDING).dst_array_element(index).descriptor_count(1).descriptor_type(vk::DescriptorType::SAMPLER)];

        unsafe {
            device.handle.update_descriptor_sets(&write_info, &[]);
        }
    }

    fn clear_sampler(&self, device: &Device, index: u32) {
        self.write_sampler(device, vk::Sampler::null(), index);
    }

    pub(crate) fn allocate_sampler_descriptor(&self, device: &Device, sampler: vk::Sampler) -> u32 {
        let mut slots = self.slots.lock().unwrap();
        let index = slots.samplers.alloc("sampler");
        self.write_sampler(device, sampler, index);
        index
    }

    pub(crate) fn release_sampler_descriptor(&self, device: &Device, index: u32) {
        let mut slots = self.slots.lock().unwrap();
        self.clear_sampler(device, index);
        slots.samplers.release(index);
    }

    fn write_sampled_image(&self, device: &Device, image_view: vk::ImageView, index: u32) {
        Self::check_index(index, self.limits.max_sampled_images, "sampled image");
        let sampler_info = [
            vk::DescriptorImageInfo {
                image_view,
                image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                sampler: vk::Sampler::null(),
            },
        ];

        let write_info = [vk::WriteDescriptorSet::default().image_info(&sampler_info).dst_set(self.set).dst_binding(SAMPLED_IMAGE_BINDING).dst_array_element(index).descriptor_count(1).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)];

        unsafe {
            device.handle.update_descriptor_sets(&write_info, &[]);
        }
    }

    fn clear_sampled_image(&self, device: &Device, index: u32) {
        self.write_sampled_image(device, vk::ImageView::null(), index);
    }

    fn write_storage_image(&self, device: &Device, image_view: vk::ImageView, index: u32) {
        Self::check_index(index, self.limits.max_storage_images, "storage image");
        let sampler_info = [
            vk::DescriptorImageInfo {
                image_view,
                image_layout: vk::ImageLayout::GENERAL,
                sampler: vk::Sampler::null(),
            },
        ];

        let write_info = [vk::WriteDescriptorSet::default().image_info(&sampler_info).dst_set(self.set).dst_binding(STORAGE_IMAGE_BINDING).dst_array_element(index).descriptor_count(1).descriptor_type(vk::DescriptorType::STORAGE_IMAGE)];

        unsafe {
            device.handle.update_descriptor_sets(&write_info, &[]);
        }
    }

    fn clear_storage_image(&self, device: &Device, index: u32) {
        self.write_storage_image(device, vk::ImageView::null(), index);
    }

    pub(crate) fn allocate_image_view_descriptors(&self, device: &Device, image_view: vk::ImageView, usage: ImageUsage) -> (u32, u32) {
        let mut slots = self.slots.lock().unwrap();
        let sampled = if usage.contains(ImageUsage::SAMPLED) {
            slots.sampled.alloc("sampled image")
        } else {
            u32::MAX
        };
        let storage = if usage.contains(ImageUsage::STORAGE) {
            slots.storage.alloc("storage image")
        } else {
            u32::MAX
        };
        if sampled != u32::MAX {
            self.write_sampled_image(device, image_view, sampled);
        }
        if storage != u32::MAX {
            self.write_storage_image(device, image_view, storage);
        }
        (sampled, storage)
    }

    pub(crate) fn release_image_view_descriptors(&self, device: &Device, sampled_index: Option<u32>, storage_index: Option<u32>) {
        let mut slots = self.slots.lock().unwrap();
        if let Some(index) = sampled_index {
            self.clear_sampled_image(device, index);
            slots.sampled.release(index);
        }
        if let Some(index) = storage_index {
            self.clear_storage_image(device, index);
            slots.storage.release(index);
        }
    }

    fn write_acceleration_structure(&self, device: &Device, acceleration_structure: vk::AccelerationStructureKHR, index: u32) {
        Self::check_index(index, self.limits.max_acceleration_structures, "acceleration structure");
        let ac_struct = [acceleration_structure];
        let mut as_info = vk::WriteDescriptorSetAccelerationStructureKHR::default().acceleration_structures(&ac_struct);

        let write_info = [vk::WriteDescriptorSet::default().push_next(&mut as_info).dst_set(self.set).dst_binding(ACCELERATION_STRUCTURE_BINDING).dst_array_element(index).descriptor_count(1).descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)];

        unsafe {
            device.handle.update_descriptor_sets(&write_info, &[]);
        }
    }

    fn clear_acceleration_structure(&self, device: &Device, index: u32) {
        self.write_acceleration_structure(device, vk::AccelerationStructureKHR::null(), index);
    }

    pub(crate) fn allocate_acceleration_structure_descriptor(&self, device: &Device, acceleration_structure: vk::AccelerationStructureKHR) -> u32 {
        let mut slots = self.slots.lock().unwrap();
        let index = slots.acceleration_structures.alloc("acceleration structure");
        self.write_acceleration_structure(device, acceleration_structure, index);
        index
    }

    pub(crate) fn release_acceleration_structure_descriptor(&self, device: &Device, index: u32) {
        let mut slots = self.slots.lock().unwrap();
        self.clear_acceleration_structure(device, index);
        slots.acceleration_structures.release(index);
    }

    pub(crate) fn cleanup(&self, device: &Device) {
        unsafe {
            device.handle.destroy_descriptor_set_layout(self.layout, None);
            device.handle.destroy_descriptor_pool(self.pool, None);
            device.handle.destroy_pipeline_layout(self.pipeline_layout, None);
        }
    }
}
