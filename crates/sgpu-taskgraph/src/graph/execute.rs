use sgpu::{AcquiredImage, Counter, GlobalBarrier, ImageBarrier, ImageLayout, PipelineStage, QueryPool};
use smallvec::SmallVec;

use super::ExternalWait;
use super::ResourcePool;
use super::compile::sync::{Barriers, SubmitId, SubmitPlan};
use super::timing::NodeTimingState;
use crate::{
    graph::{Heap, NodeDeclaration},
    node::ExecutionContext,
    resource::ImageViewRef,
};

/// Counters produced by the submits recorded so far in this frame.
struct FrameState {
    counters: [Vec<Option<Counter>>; 3],
    last: [Option<Counter>; 3],
}

impl FrameState {
    fn new(plan: &SubmitPlan) -> FrameState {
        FrameState {
            counters: std::array::from_fn(|queue| vec![None; plan.submits[queue].len()]),
            last: [None, None, None],
        }
    }
}

/// Everything one frame contributes to its submits
struct FrameCtx<'a, D> {
    pool: &'a ResourcePool,
    acquired: Option<&'a AcquiredImage>,
    data: &'a D,
    curr: usize,
    frame_fresh: bool,
    /// The counters of this slot's own last run.
    ring: [Option<Counter>; 3],
    /// The last counter submitted on each queue before this frame. A
    /// resource shared across slots was last used there.
    shared_seed: [Option<Counter>; 3],
    timing: Option<&'a QueryPool>,
    external_wait: &'a [ExternalWait],
}

/// How far execution has progressed across the frames in flight.
pub(crate) struct RuntimeInfo {
    pub(crate) executed_once: bool,
    pub(crate) curr_frame: usize,
    pub(crate) per_frame_counters: Vec<[Option<Counter>; 3]>,
    pub(crate) frame_executed: Vec<bool>,
    /// The most recent counter submitted on each queue, across every slot.
    pub(crate) last_queue_counters: [Option<Counter>; 3],
}

impl RuntimeInfo {
    pub(crate) fn new(frames_in_flight: usize) -> Self {
        Self {
            executed_once: false,
            curr_frame: 0,
            per_frame_counters: vec![[None, None, None]; frames_in_flight],
            frame_executed: vec![false; frames_in_flight],
            last_queue_counters: [None, None, None],
        }
    }
}

pub(crate) struct CompiledGraph<'g, R, D> {
    pub(crate) declarations: Vec<NodeDeclaration<'g, R, D>>,
    pub(crate) plan: SubmitPlan,
    pub(crate) heaps: Vec<Heap>,
    pub(crate) runtime: RuntimeInfo,
}

impl<'g, R: 'g, D: 'g> CompiledGraph<'g, R, D> {
    pub(crate) fn run(&mut self, pool: &mut ResourcePool, timing_enabled: bool, timing_state: &mut Option<NodeTimingState>, pending_before_frame: &[Option<Counter>; 3], acquired: Option<&AcquiredImage>, external_wait: &[ExternalWait], data: &D) -> SmallVec<[Counter; 3]> {
        let slot_count = self.runtime.per_frame_counters.len();

        if let Some(acquired) = acquired {
            self.runtime.curr_frame = acquired.frame_slot() % slot_count;
        } else {
            self.runtime.curr_frame = (self.runtime.curr_frame + 1) % slot_count;
        }

        let curr = self.runtime.curr_frame;
        let slot_fresh = !self.runtime.frame_executed[curr];
        let shared_seed = self.runtime.last_queue_counters;
        let ring = self.runtime.per_frame_counters[curr];

        self.ensure_timing_pools(timing_enabled, timing_state, self.declarations.len(), pending_before_frame);
        pool.refresh_views(pending_before_frame);

        let timing = self.timing_pool(timing_enabled, timing_state, curr);
        let mut frame = FrameState::new(&self.plan);

        {
            let ctx = FrameCtx {
                pool,
                acquired,
                data,
                curr,
                frame_fresh: slot_fresh,
                ring,
                shared_seed,
                timing,
                external_wait,
            };

            self.drain(&ctx, &mut frame);
        }

        for queue in 0..3 {
            let slot_counter = frame.last[queue].or(ring[queue]);
            self.runtime.per_frame_counters[curr][queue] = slot_counter;
            self.runtime.last_queue_counters[queue] = frame.last[queue].or(self.runtime.last_queue_counters[queue]);
        }
        self.runtime.frame_executed[curr] = true;
        self.runtime.executed_once = true;

        self.mark_timing_written(timing_enabled, timing_state, curr);

        let counters: SmallVec<[Counter; 3]> = frame.last.into_iter().flatten().collect();
        assert!(!counters.is_empty(), "graph has no nodes");
        counters
    }

    fn drain(&self, ctx: &FrameCtx<'_, D>, frame: &mut FrameState) {
        for &id in &self.plan.order {
            self.record_submit(ctx, frame, id);
        }

        debug_assert_eq!(self.plan.order.len(), self.plan.submits.iter().map(Vec::len).sum::<usize>(), "plan must be acyclic: every submit drains");
    }

    fn record_submit(&self, ctx: &FrameCtx<'_, D>, frame: &mut FrameState, id: SubmitId) {
        let submit = &self.plan.submits[id.queue][id.index];

        let mut waits: SmallVec<[(Counter, PipelineStage); 3]> = SmallVec::new();
        for wait in &submit.waits {
            let counter = frame.counters[wait.source.queue][wait.source.index].expect("a submit only drains after its sources");
            waits.push((counter, wait.stage));
        }
        for slot in &submit.previous_waits {
            let counters = if slot.shared {
                ctx.shared_seed
            } else {
                ctx.ring
            };
            if let Some(counter) = counters[slot.queue as usize] {
                waits.push((counter, slot.stage));
            }
        }

        let mut cmd = sgpu::record(submit.queue);

        if submit.acquire
            && let Some(acquired) = ctx.acquired
        {
            cmd.wait_for_swapchain_image(acquired);
        }
        for &(counter, stage) in &waits {
            cmd.wait_for(counter, stage);
        }
        if id.index == 0 && !ctx.external_wait.is_empty() {
            for wait in ctx.external_wait {
                cmd.wait_for(wait.counter, wait.stage);
            }
        }

        for batch in &submit.exec_batches {
            let before = if ctx.frame_fresh {
                &batch.first_frame_barriers
            } else {
                &batch.before_barriers
            };
            self.record_barriers(ctx, &mut cmd, before);

            {
                let mut exec = ExecutionContext {
                    cmd: &mut cmd,
                    pool: ctx.pool,
                    curr_frame: ctx.curr,
                };
                for &node in &batch.nodes {
                    let first = (node as u32) * 2;

                    if let Some(pool) = ctx.timing {
                        exec.cmd.reset_query_pool(pool, first, 2);
                        exec.cmd.write_timestamp(pool, first, PipelineStage::ALL_COMMANDS);
                    }

                    self.declarations[node].built.execute(ctx.data, &mut exec);

                    if let Some(pool) = ctx.timing {
                        exec.cmd.write_timestamp(pool, first + 1, PipelineStage::ALL_COMMANDS);
                    }
                }
            }

            self.record_barriers(ctx, &mut cmd, &batch.after_barriers);
        }

        if submit.terminal
            && let Some(acquired) = ctx.acquired
        {
            cmd.signal_present_on_submit(acquired);
        }

        let counter = sgpu::submit(std::slice::from_ref(&cmd));
        frame.counters[id.queue][id.index] = Some(counter);
        frame.last[id.queue] = Some(counter);
    }

    fn record_barriers(&self, ctx: &FrameCtx<'_, D>, cmd: &mut sgpu::CommandBuffer, planned: &Barriers) {
        let images: SmallVec<[ImageBarrier<'_>; 8]> = planned
            .images
            .iter()
            .map(|image| ImageBarrier {
                view: match image.view {
                    ImageViewRef::Default => ctx.pool.get_image(image.image).image_at(ctx.curr).default_view(),
                    ImageViewRef::Registered(view) => ctx.pool.view(view, ctx.curr),
                },
                previous_accesses: &image.previous,
                next_accesses: &image.next,
                previous_layout: ImageLayout::Optimal,
                next_layout: ImageLayout::Optimal,
                discard_contents: image.discard,
            })
            .collect();

        if images.is_empty() && planned.global.previous.is_empty() {
            return;
        }

        let global = (!planned.global.previous.is_empty()).then_some(GlobalBarrier {
            previous_accesses: &planned.global.previous,
            next_accesses: &planned.global.next,
        });
        cmd.barriers(global.as_ref(), &images);
    }

    /// Create the timestamp pools the current timing settings need.
    fn ensure_timing_pools(&self, enabled: bool, timing: &mut Option<NodeTimingState>, node_count: usize, pending_before_frame: &[Option<Counter>; 3]) {
        if !enabled || node_count == 0 {
            return;
        }

        let slot_count = self.runtime.per_frame_counters.len();
        let query_count = u32::try_from(node_count.checked_mul(2).expect("node count overflows usize")).expect("too many nodes for timestamp queries");

        if timing.as_ref().is_some_and(|timing| timing.query_count == query_count && timing.pools.len() == slot_count) {
            return;
        }

        for counter in pending_before_frame.iter().flatten() {
            sgpu::wait(*counter);
        }
        *timing = Some(NodeTimingState::new(slot_count, query_count));
    }

    /// The timestamp pool of `slot`, or `None` when timing is off.
    fn timing_pool<'a>(&self, enabled: bool, timing: &'a Option<NodeTimingState>, slot: usize) -> Option<&'a QueryPool> {
        if !enabled {
            return None;
        }

        timing.as_ref().and_then(|timing| timing.pools.get(slot))
    }

    fn mark_timing_written(&self, enabled: bool, timing: &mut Option<NodeTimingState>, slot: usize) {
        if enabled
            && let Some(timing) = timing
            && let Some(written) = timing.written.get_mut(slot)
        {
            *written = true;
        }
    }
}
