use ash::vk::{self, FenceCreateFlags};
use gpu_allocator::vulkan::Allocation;
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use std::sync::atomic::{AtomicU8, Ordering};

use crate::{
    Format, Image, ImageUsage, ImageView, ImageViewDescription, QueueType,
    backend::{
        context::Context,
        instance::Instance,
        resources::{AllocationSource, InnerImage},
    },
    swapchain::{AcquiredImage, CompositeAlpha, PresentMode, SwapchainDescription, SwapchainError},
};

pub(crate) struct SwapchainSupport {
    pub capabilities: vk::SurfaceCapabilitiesKHR,
    pub formats: Vec<vk::SurfaceFormatKHR>,
    pub present_modes: Vec<vk::PresentModeKHR>,
}

pub(crate) struct Surface {
    pub(crate) handle: vk::SurfaceKHR,
    pub(crate) loader: ash::khr::surface::Instance,
}

impl Surface {
    pub(crate) fn get_swapchain_support(&self, physical_device: ash::vk::PhysicalDevice) -> Option<SwapchainSupport> {
        unsafe {
            let capabilities = self.loader.get_physical_device_surface_capabilities(physical_device, self.handle).ok()?;

            let formats = self.loader.get_physical_device_surface_formats(physical_device, self.handle).ok()?;

            let present_modes = self.loader.get_physical_device_surface_present_modes(physical_device, self.handle).ok()?;

            if formats.is_empty() || present_modes.is_empty() {
                None
            } else {
                Some(SwapchainSupport {
                    capabilities,
                    formats,
                    present_modes,
                })
            }
        }
    }

    pub(crate) fn create_surface<W: HasDisplayHandle + HasWindowHandle>(instance: &Instance, window: &W) -> Surface {
        let raw_window = window.window_handle().unwrap().as_raw();
        let raw_display = window.display_handle().unwrap().as_raw();

        use raw_window_handle::{RawDisplayHandle, RawWindowHandle};

        let surface_handle = match (raw_window, raw_display) {
            (RawWindowHandle::Win32(w), RawDisplayHandle::Windows(_)) => {
                let info = ash::vk::Win32SurfaceCreateInfoKHR::default().hinstance(w.hinstance.unwrap().get()).hwnd(w.hwnd.get());
                let loader = ash::khr::win32_surface::Instance::new(&instance.entry, &instance.handle);
                unsafe { loader.create_win32_surface(&info, None).expect("Failed to create surface") }
            }
            (RawWindowHandle::Xcb(w), RawDisplayHandle::Xcb(d)) => {
                let info = ash::vk::XcbSurfaceCreateInfoKHR::default().connection(d.connection.unwrap().as_ptr()).window(w.window.get());
                let loader = ash::khr::xcb_surface::Instance::new(&instance.entry, &instance.handle);
                unsafe { loader.create_xcb_surface(&info, None).expect("Failed to create surface") }
            }
            (RawWindowHandle::Xlib(w), RawDisplayHandle::Xlib(d)) => {
                let info = ash::vk::XlibSurfaceCreateInfoKHR::default().dpy(d.display.unwrap().as_ptr() as *mut _).window(w.window);
                let loader = ash::khr::xlib_surface::Instance::new(&instance.entry, &instance.handle);
                unsafe { loader.create_xlib_surface(&info, None).expect("Failed to create surface") }
            }
            (RawWindowHandle::Wayland(w), RawDisplayHandle::Wayland(d)) => {
                let info = ash::vk::WaylandSurfaceCreateInfoKHR::default().display(d.display.as_ptr()).surface(w.surface.as_ptr());
                let loader = ash::khr::wayland_surface::Instance::new(&instance.entry, &instance.handle);
                unsafe { loader.create_wayland_surface(&info, None).expect("Failed to create surface") }
            }
            (RawWindowHandle::AppKit(w), RawDisplayHandle::AppKit(_)) => {
                let info = ash::vk::MetalSurfaceCreateInfoEXT::default().layer(w.ns_view.as_ptr());
                let loader = ash::ext::metal_surface::Instance::new(&instance.entry, &instance.handle);
                unsafe { loader.create_metal_surface(&info, None).expect("Failed to create surface") }
            }

            _ => panic!("Unsupported platform or mismatched window/display handle"),
        };

        Surface {
            handle: surface_handle,
            loader: ash::khr::surface::Instance::new(&instance.entry, &instance.handle),
        }
    }

    pub(crate) fn cleanup(&self) {
        unsafe {
            self.loader.destroy_surface(self.handle, None);
        }
    }
}

pub(crate) struct InnerSwapchain {
    pub(crate) ctx: &'static Context,
    handle: vk::SwapchainKHR,
    swapchain_loader: ash::khr::swapchain::Device,
    pub(crate) swapchain_description: SwapchainDescription,

    images: Vec<Image>,
    acquire_semaphores: Vec<vk::Semaphore>,
    present_semaphores: Vec<vk::Semaphore>,
    fences: Vec<vk::Fence>,
    present_states: Vec<AtomicU8>,

    pub(crate) actual_image_count: usize,
    /// Number of CPU frame slots. Decoupled from the swapchain image count so
    /// acquiring one frame's image never stalls on a slot's previous present.
    pub(crate) slot_count: usize,
    pub(crate) actual_format: Format,
    pub(crate) present_mode: PresentMode,
    frame_timeline: usize,

    pub(crate) extent: vk::Extent2D,
}

impl InnerSwapchain {
    pub(crate) fn new(surface: &Surface, swapchain_description: &SwapchainDescription, old_swapchain: Option<&InnerSwapchain>, ctx: &'static Context) -> InnerSwapchain {
        let swapchain_loader = ash::khr::swapchain::Device::new(&ctx.instance.handle, &ctx.device.handle);

        let support = surface.get_swapchain_support(ctx.device.physical_device.handle).expect("Swapchain not supported!!");

        let present_mode_vk = match swapchain_description.present_mode.to_vk() {
            Some(requested) if support.present_modes.contains(&requested) => requested,
            Some(requested) => {
                println!("Requested present mode {:?} is not supported; falling back to FIFO", swapchain_description.present_mode);
                let _ = requested;
                vk::PresentModeKHR::FIFO
            }
            None => {
                // Auto preserves the historical behavior.
                if support.present_modes.contains(&vk::PresentModeKHR::MAILBOX) {
                    vk::PresentModeKHR::MAILBOX
                } else {
                    vk::PresentModeKHR::FIFO
                }
            }
        };
        let present_mode = PresentMode::from_vk(present_mode_vk).unwrap_or(PresentMode::Fifo);

        let composite_alpha = swapchain_description.composite_alpha.to_vk();
        let composite_alpha = if support.capabilities.supported_composite_alpha.contains(composite_alpha) {
            composite_alpha
        } else {
            let fallbacks = [
                CompositeAlpha::Opaque,
                CompositeAlpha::PreMultiplied,
                CompositeAlpha::PostMultiplied,
                CompositeAlpha::Inherit,
            ];
            fallbacks.into_iter().map(CompositeAlpha::to_vk).find(|&candidate| support.capabilities.supported_composite_alpha.contains(candidate)).unwrap_or(vk::CompositeAlphaFlagsKHR::OPAQUE)
        };

        let requested_usage = swapchain_description.image_usage.to_vk();
        let image_usage = requested_usage & support.capabilities.supported_usage_flags;
        let image_usage = if image_usage.is_empty() {
            vk::ImageUsageFlags::COLOR_ATTACHMENT
        } else {
            image_usage
        };

        let requested_format = swapchain_description.format.to_vk();

        let surface_format = {
            support
                .formats
                .iter()
                .copied()
                .find(|f| f.format == requested_format && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR)
                .or_else(|| {
                    // if there is a single Format::UNDEFINED, we can use any format
                    Some(support.formats.iter().copied().find(|f| f.format != vk::Format::UNDEFINED && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR).unwrap_or(vk::SurfaceFormatKHR {
                        format: requested_format,
                        color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
                    }))
                })
                .unwrap()
        };

        let actual_format = Format::from_vk(surface_format.format).unwrap_or_else(|| panic!("swapchain selected Vulkan format {:?}, which sgpu::Format does not model yet", surface_format.format));

        // report back if the selected format is different from the one asked for.
        if surface_format.format != requested_format {
            println!("Requested swapchain format {:?} is not supported; using {:?}. Build pipelines with swapchain.format().", swapchain_description.format, actual_format);
        }

        let extent = {
            if support.capabilities.current_extent.width != u32::MAX {
                support.capabilities.current_extent
            } else {
                vk::Extent2D {
                    width: swapchain_description.width.clamp(support.capabilities.min_image_extent.width, support.capabilities.max_image_extent.width),
                    height: swapchain_description.height.clamp(support.capabilities.min_image_extent.height, support.capabilities.max_image_extent.height),
                }
            }
        };

        let image_count = {
            let min = support.capabilities.min_image_count;
            let max = support.capabilities.max_image_count;
            let requested = swapchain_description.image_count.unwrap_or_else(|| swapchain_description.frames_in_flight.saturating_add(1)).max(swapchain_description.frames_in_flight.max(1));
            if max == 0 {
                requested.max(min)
            } else {
                requested.clamp(min, max)
            }
        };

        let create_info = vk::SwapchainCreateInfoKHR::default()
            .surface(surface.handle)
            .min_image_count(image_count)
            .image_format(surface_format.format)
            .image_color_space(surface_format.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(image_usage)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(support.capabilities.current_transform)
            .composite_alpha(composite_alpha)
            .present_mode(present_mode_vk)
            .clipped(swapchain_description.clipped)
            .old_swapchain(match old_swapchain {
                Some(s) => s.handle,
                None => vk::SwapchainKHR::null(),
            });

        let swapchain = unsafe { swapchain_loader.create_swapchain(&create_info, None).expect("Failed to create swapchain") };
        let images = unsafe { swapchain_loader.get_swapchain_images(swapchain).expect("Failed to get swapchain images") };
        let actual_image_count = images.len();

        let inner_images: Vec<_> = images
            .iter()
            .map(|img| InnerImage {
                image: *img,
                format: surface_format.format,
                allocation: AllocationSource::Dedicated(Allocation::default()),
                usage: ImageUsage::from_vk(image_usage),
            })
            .collect();

        let ids = inner_images
            .into_iter()
            .map(|img| {
                let raw_image = img.image;
                let format = img.format;
                let inner_view = ctx.device.create_image_view(&img, &ImageViewDescription::default(), img.usage);
                let raw = inner_view.view;
                let view_id = ctx.image_views.write().unwrap().insert(inner_view);
                let image_id = ctx.images.write().unwrap().insert(img);

                Image {
                    raw: raw_image,
                    default_view: ImageView {
                        raw,
                        id: view_id,
                        sampled_index: u32::MAX,
                        storage_index: u32::MAX,
                    },
                    id: image_id,
                    format,
                }
            })
            .collect();

        let slot_count = (swapchain_description.frames_in_flight as usize).min(actual_image_count).max(1);
        let acquire_semaphores = unsafe { (0..slot_count).map(|_| ctx.device.handle.create_semaphore(&vk::SemaphoreCreateInfo::default(), None).unwrap()).collect() };
        let present_semaphores = unsafe { (0..actual_image_count).map(|_| ctx.device.handle.create_semaphore(&vk::SemaphoreCreateInfo::default(), None).unwrap()).collect() };

        let fences = unsafe { (0..slot_count).map(|_| ctx.device.handle.create_fence(&vk::FenceCreateInfo::default().flags(FenceCreateFlags::SIGNALED), None).unwrap()).collect() };
        let present_states = (0..slot_count).map(|_| AtomicU8::new(0)).collect();

        InnerSwapchain {
            ctx,
            handle: swapchain,
            swapchain_loader,
            images: ids,
            swapchain_description: *swapchain_description,
            acquire_semaphores,
            present_semaphores,
            fences,
            present_states,
            actual_image_count,
            slot_count,
            actual_format,
            present_mode,
            frame_timeline: 0,
            extent,
        }
    }

    pub(crate) fn acquire_image(&mut self) -> Result<AcquiredImage, SwapchainError> {
        let ctx = self.ctx;
        let slot = self.frame_timeline;

        unsafe {
            ctx.device.handle.wait_for_fences(&[self.fences[slot]], true, u64::MAX).map_err(SwapchainError::from_vk)?;
            ctx.device.handle.reset_fences(&[self.fences[slot]]).map_err(SwapchainError::from_vk)?;
        }
        self.present_states[slot].store(0, Ordering::Release);

        let acquire_info = vk::AcquireNextImageInfoKHR::default().swapchain(self.handle).timeout(u64::MAX).semaphore(self.acquire_semaphores[slot]).device_mask(1);

        let (index, suboptimal) = unsafe { self.swapchain_loader.acquire_next_image2(&acquire_info) }.map_err(SwapchainError::from_vk)?;
        let image_index = index as usize;
        assert!(image_index < self.images.len(), "swapchain returned image index {image_index} out of range");

        Ok(AcquiredImage {
            image: self.images[image_index],
            image_index,
            acquire_semaphore: self.acquire_semaphores[slot],
            present_semaphore: self.present_semaphores[image_index],
            present_fence: self.fences[slot],
            present_state: &self.present_states[slot] as *const AtomicU8,
            slot,
            slot_count: self.slot_count,
            suboptimal,
        })
    }

    pub(crate) fn present(&mut self, acquired_image: &AcquiredImage) -> Result<(), SwapchainError> {
        let ctx = self.ctx;
        let state = unsafe { (*acquired_image.present_state).load(Ordering::Acquire) };
        if state == 0 {
            return Err(SwapchainError::PresentNotSignaled);
        }
        let queue_type = QueueType::QUEUE_TYPES[usize::from(state - 1)];
        let queue = ctx.queues.get_queue(queue_type);

        let presented = queue.with_lock(|queue| unsafe {
            match self.swapchain_loader.queue_present(queue.queue, &vk::PresentInfoKHR::default().swapchains(&[self.handle]).image_indices(&[acquired_image.image_index as u32]).wait_semaphores(&[acquired_image.present_semaphore])) {
                Ok(false) => Ok(()),
                Ok(true) => Err(SwapchainError::Suboptimal),
                Err(error) => Err(SwapchainError::from_vk(error)),
            }
        });

        match presented {
            Ok(()) => {
                self.frame_timeline = (acquired_image.slot + 1) % self.slot_count;
                Ok(())
            }
            Err(SwapchainError::Suboptimal) => {
                self.frame_timeline = (acquired_image.slot + 1) % self.slot_count;
                Err(SwapchainError::Suboptimal)
            }
            Err(error) => Err(error),
        }
    }

    pub(crate) fn cleanup(&self) {
        let ctx = self.ctx;

        self.images.iter().for_each(|img| {
            ctx.images.write().unwrap().remove(img.id).unwrap();
            let view = ctx.image_views.write().unwrap().remove(img.default_view.id).unwrap();
            ctx.device.destroy_image_view(view);
        });

        unsafe {
            self.acquire_semaphores.iter().for_each(|s| ctx.device.handle.destroy_semaphore(*s, None));
            self.present_semaphores.iter().for_each(|s| ctx.device.handle.destroy_semaphore(*s, None));
            self.fences.iter().for_each(|f| ctx.device.handle.destroy_fence(*f, None));
            self.swapchain_loader.destroy_swapchain(self.handle, None);
        }
    }
}
