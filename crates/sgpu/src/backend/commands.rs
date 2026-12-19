use std::{cell::RefCell, sync::Mutex};

use ash::vk;
use smallvec::{SmallVec, smallvec};

use crate::{Counter, commands::*};

use super::{context::Context, descriptors::BINDLESS_SET, device::Device};

pub(crate) struct Queues {
    pub(crate) queue_type_to_queue: [usize; 3],
    pub(crate) queues: SmallVec<[Queue; 3]>,
}

impl Queues {
    pub(crate) fn get_queue(&self, queue_type: QueueType) -> &Queue {
        &self.queues[self.queue_type_to_queue[queue_type as usize]]
    }
}

pub(crate) struct Queue {
    pub(crate) queue: vk::Queue,
    pub(crate) queue_type: QueueType,
    pub(crate) semaphore: vk::Semaphore,
    pub(crate) cpu_signaled_value: Mutex<u64>, // mutex is okay as this enforeces the vulkan constraint of queue being single threaded
    pub(crate) queue_lock: Mutex<()>,
}

impl Queue {
    pub(crate) fn with_lock<R, F: FnOnce(&Self) -> R>(&self, f: F) -> R {
        let _gaurd = self.queue_lock.lock().unwrap();
        f(self)
    }

    pub(crate) fn submit(&self, device: &Device, command_buffers: &[CommandBuffer]) -> Counter {
        // a submit scartch to reuse memory, idk if this is needed but here goes nothing ig
        struct SubmitScratch {
            waits: Vec<vk::SemaphoreSubmitInfo<'static>>,
            cmd_infos: Vec<vk::CommandBufferSubmitInfo<'static>>,
            signals: Vec<vk::SemaphoreSubmitInfo<'static>>,
        }

        impl SubmitScratch {
            fn clear(&mut self) {
                self.waits.clear();
                self.cmd_infos.clear();
                self.signals.clear();
            }
        }

        // do i even need thread local here
        thread_local! {
            static SUBMIT_SCRATCH: RefCell<SubmitScratch> = const { RefCell::new(SubmitScratch {
                waits: Vec::new(),
                cmd_infos: Vec::new(),
                signals: Vec::new(),
            }) };
        }

        let mut present_signal: Option<vk::Semaphore> = None;
        let mut present_fence: Option<vk::Fence> = None;
        let mut present_state: Option<usize> = None;

        for cmd in command_buffers {
            if let Some((semaphore, fence, state)) = cmd.present {
                if present_signal.is_none() {
                    present_signal = Some(semaphore);
                }
                if present_fence.is_none() {
                    present_fence = Some(fence);
                }
                if present_state.is_none() {
                    present_state = Some(state);
                }
            }
            unsafe {
                device.handle.end_command_buffer(cmd.handle).expect("vkEndCommandBuffer failed");
            }
        }

        // man do i even need a scratch..
        // hmm
        // submit is called so many times probs can just use it
        self.with_lock(|queue| {
            SUBMIT_SCRATCH.with(|s| {
                let mut scratch = s.borrow_mut();
                scratch.clear();

                for cmd in command_buffers {
                    scratch.waits.extend_from_slice(&cmd.waits);
                    scratch.cmd_infos.push(vk::CommandBufferSubmitInfo::default().command_buffer(cmd.handle));
                }

                let mut signal_value = queue.cpu_signaled_value.lock().unwrap();
                *signal_value += 1;
                let counter = Counter::encode(queue.queue_type, *signal_value);

                scratch.signals.push(
                    vk::SemaphoreSubmitInfo::default().semaphore(queue.semaphore).value(*signal_value).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS), // how can i chage this??
                );
                if let Some(semaphore) = present_signal {
                    scratch.signals.push(vk::SemaphoreSubmitInfo::default().semaphore(semaphore).value(0).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS));
                }

                let submit_infos = [vk::SubmitInfo2::default().wait_semaphore_infos(&scratch.waits).command_buffer_infos(&scratch.cmd_infos).signal_semaphore_infos(&scratch.signals)];

                unsafe {
                    device.handle.queue_submit2(queue.queue, &submit_infos, present_fence.unwrap_or(vk::Fence::null())).expect("vkQueueSubmit2 failed");
                }

                if let Some(state) = present_state {
                    let state = state as *const std::sync::atomic::AtomicU8;
                    unsafe {
                        (*state).store(queue.queue_type as u8 + 1, std::sync::atomic::Ordering::Release);
                    }
                }

                counter
            })
        })
    }

    pub(crate) fn poll(&self, device: &Device, value: u64) -> bool {
        let current_value = unsafe { device.handle.get_semaphore_counter_value(self.semaphore).unwrap() };
        current_value >= value
    }
}

#[derive(Clone, Copy)]
enum CommandBufferSlotState {
    Free,
    Recording,
    Submitted(Counter),
}

struct CommandPool {
    ctx: &'static Context,
    pool: vk::CommandPool,
    buffers: Vec<vk::CommandBuffer>,
    states: Vec<CommandBufferSlotState>,
    used: bool,
    queue_type: QueueType,
}

impl CommandPool {
    fn new(queue_family_index: u32, queue_type: QueueType, ctx: &'static Context) -> Self {
        let pool = ctx.device.create_command_pool(queue_family_index);

        CommandPool {
            ctx,
            pool,
            buffers: Vec::new(),
            states: Vec::new(),
            used: false,
            queue_type,
        }
    }

    fn reset(&mut self) {
        unsafe {
            self.ctx.device.handle.reset_command_pool(self.pool, vk::CommandPoolResetFlags::empty()).expect("vkResetCommandPool failed");
        }

        for state in &mut self.states {
            *state = CommandBufferSlotState::Free;
        }
        self.used = false;
    }

    fn allocate_command_buffer(&mut self) -> (usize, vk::CommandBuffer) {
        let device = &self.ctx.device.handle;
        let desc = &self.ctx.bindless_descriptor_set;

        let idx = self.states.iter().position(|state| matches!(state, CommandBufferSlotState::Free));
        let idx = match idx {
            Some(idx) => idx,
            None => {
                let new = unsafe { device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(self.pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(8)).expect("Failed to allocate Command buffer") };
                let start = self.buffers.len();
                self.buffers.extend_from_slice(&new);
                self.states.resize(start + new.len(), CommandBufferSlotState::Free);
                start
            }
        };

        let buf = self.buffers[idx];
        self.states[idx] = CommandBufferSlotState::Recording;
        self.used = true;

        unsafe {
            device.begin_command_buffer(buf, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).expect("Failed to begin command buffer");

            match self.queue_type {
                QueueType::Compute => device.cmd_bind_descriptor_sets(buf, vk::PipelineBindPoint::COMPUTE, desc.pipeline_layout, BINDLESS_SET, &[desc.set], &[]),
                QueueType::Graphics => {
                    device.cmd_bind_descriptor_sets(buf, vk::PipelineBindPoint::GRAPHICS, desc.pipeline_layout, BINDLESS_SET, &[desc.set], &[]);
                    device.cmd_bind_descriptor_sets(buf, vk::PipelineBindPoint::COMPUTE, desc.pipeline_layout, BINDLESS_SET, &[desc.set], &[]);
                }
                _ => {}
            };
        }

        (idx, buf)
    }

    fn is_free(&self) -> bool {
        self.states.iter().all(|state| match state {
            CommandBufferSlotState::Free => true,
            CommandBufferSlotState::Recording => false,
            CommandBufferSlotState::Submitted(counter) => self.ctx.poll(*counter),
        })
    }

    fn mark_submitted(&mut self, cmd_buffer_id: usize, counter: Counter) {
        debug_assert!(matches!(self.states.get(cmd_buffer_id), Some(CommandBufferSlotState::Recording)));
        if let Some(state) = self.states.get_mut(cmd_buffer_id) {
            *state = CommandBufferSlotState::Submitted(counter);
        }
    }

    fn release_unsubmitted(&mut self, cmd_buffer_id: usize) {
        if matches!(self.states.get(cmd_buffer_id), Some(CommandBufferSlotState::Recording)) {
            unsafe {
                self.ctx.device.handle.reset_command_buffer(self.buffers[cmd_buffer_id], vk::CommandBufferResetFlags::empty()).expect("vkResetCommandBuffer failed");
            }
            self.states[cmd_buffer_id] = CommandBufferSlotState::Free;
        }
    }
}

impl Drop for CommandPool {
    fn drop(&mut self) {
        self.ctx.device.destroy_command_pool(self.pool);
    }
}

#[derive(Clone, Copy)]
pub(crate) struct CommandBufferAllocation {
    pub(crate) cmd_pool_id: usize,
    pub(crate) cmd_buffer_id: usize,
}

pub(crate) struct CommandPoolRing {
    head: usize,
    pools: Vec<CommandPool>,
    queue_type: QueueType,
    queue_family_index: u32,
    ctx: &'static Context,
}

impl CommandPoolRing {
    pub(crate) fn new(queue_type: QueueType, queue_family_index: u32, initial_size: usize, ctx: &'static Context) -> Self {
        Self {
            head: 0,
            pools: (0..initial_size).map(|_| CommandPool::new(queue_family_index, queue_type, ctx)).collect(),
            queue_family_index,
            queue_type,
            ctx,
        }
    }

    fn get(&mut self) -> (CommandBufferAllocation, vk::CommandBuffer) {
        let len = self.pools.len();

        for i in 0..len {
            let id = (self.head + i) % len;

            if self.pools[id].is_free() {
                if self.pools[id].used {
                    self.pools[id].reset();
                }

                self.head = id;
                let (buffer_id, buf) = self.pools[id].allocate_command_buffer();
                return (
                    CommandBufferAllocation {
                        cmd_pool_id: id,
                        cmd_buffer_id: buffer_id,
                    },
                    buf,
                );
            }
        }

        self.pools.push(CommandPool::new(self.queue_family_index, self.queue_type, self.ctx));
        let id = self.pools.len() - 1;
        let (buffer_id, buf) = self.pools[id].allocate_command_buffer();

        (
            CommandBufferAllocation {
                cmd_pool_id: id,
                cmd_buffer_id: buffer_id,
            },
            buf,
        )
    }

    // just gets called by vkSubmit
    fn mark_submitted(&mut self, cmd_alloc_info: CommandBufferAllocation, counter: Counter) {
        self.pools[cmd_alloc_info.cmd_pool_id].mark_submitted(cmd_alloc_info.cmd_buffer_id, counter);
    }

    fn release_unsubmitted(&mut self, cmd_alloc_info: CommandBufferAllocation) {
        if let Some(pool) = self.pools.get_mut(cmd_alloc_info.cmd_pool_id) {
            pool.release_unsubmitted(cmd_alloc_info.cmd_buffer_id);
        }
    }
}

pub(crate) struct ThreadCommandPools {
    pub(crate) queue_type_to_queue: [usize; 3],
    pub(crate) rings: SmallVec<[CommandPoolRing; 3]>,
}

impl ThreadCommandPools {
    pub(crate) fn record(&mut self, queue_type: QueueType, ctx: &'static Context) -> CommandBuffer {
        let ring = &mut self.rings[self.queue_type_to_queue[queue_type as usize]];
        let (cmd_alloc_info, handle) = ring.get();

        CommandBuffer {
            handle,
            queue: queue_type,
            cmd_alloc_info,
            waits: smallvec![],
            ctx,
            thread_id: std::thread::current().id(),
            present: None,
            deferred_destroys: std::sync::Mutex::new(Vec::new()),
            submitted: std::sync::atomic::AtomicBool::new(false),
        }
    }

    pub(crate) fn mark_submitted(&mut self, queue_type: QueueType, cmd_alloc_info: CommandBufferAllocation, counter: Counter) {
        self.rings[self.queue_type_to_queue[queue_type as usize]].mark_submitted(cmd_alloc_info, counter);
    }

    pub(crate) fn release_unsubmitted(&mut self, queue_type: QueueType, cmd_alloc_info: CommandBufferAllocation) {
        self.rings[self.queue_type_to_queue[queue_type as usize]].release_unsubmitted(cmd_alloc_info);
    }
}
