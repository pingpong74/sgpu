use sgpu::{AccessType, ImageSubresources, PipelineStage, QueueType};

use crate::{PassImageId, resource::ImageViewRef};

use super::{GraphError, NodeDeclaration, QUEUES, schedule::Schedule, timeline::*};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct SubmitId {
    pub(crate) queue: usize,
    pub(crate) index: usize,
}

#[derive(Debug)]
pub(crate) struct SubmitBatch {
    pub(crate) queue: QueueType,
    pub(crate) exec_batches: Vec<ExecutionBatch>,
    pub(crate) waits: Vec<Wait>,
    pub(crate) previous_waits: Vec<SlotWait>,
    pub(crate) signals: Vec<SubmitId>,
    pub(crate) acquire: bool,
    pub(crate) terminal: bool,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Wait {
    pub(crate) source: SubmitId,
    pub(crate) stage: PipelineStage,
}

/// Waits on the last counter from a given queue from last frame
#[derive(Clone, Copy, Debug)]
pub(crate) struct SlotWait {
    pub(crate) queue: QueueType,
    pub(crate) stage: PipelineStage,
    /// The resource is one object across frame slots: its last use was the
    /// previous frame's, on whatever slot ran then.
    pub(crate) shared: bool,
}

#[derive(Default, Debug)]
pub(crate) struct ExecutionBatch {
    pub(crate) nodes: Vec<usize>,
    pub(crate) before_barriers: Barriers,
    pub(crate) first_frame_barriers: Barriers,
    /// Recorded after the nodes, every frame
    pub(crate) after_barriers: Barriers,
}

#[derive(Clone, Debug)]
pub(crate) struct CompiledImageBarrier {
    pub(crate) image: PassImageId,
    pub(crate) view: ImageViewRef,
    pub(crate) previous: Vec<AccessType>,
    pub(crate) next: Vec<AccessType>,
    pub(crate) discard: bool,
}

#[derive(Clone, Default, Debug)]
pub(crate) struct CompiledGlobalBarrier {
    pub(crate) previous: Vec<AccessType>,
    pub(crate) next: Vec<AccessType>,
}

#[derive(Clone, Default, Debug)]
pub(crate) struct Barriers {
    pub(crate) images: Vec<CompiledImageBarrier>,
    pub(crate) global: CompiledGlobalBarrier,
}

impl Barriers {
    pub(crate) fn add_global(&mut self, previous: &[AccessType], next: &[AccessType]) {
        for &access in previous {
            if !self.global.previous.contains(&access) {
                self.global.previous.push(access);
            }
        }
        for &access in next {
            if !self.global.next.contains(&access) {
                self.global.next.push(access);
            }
        }
    }
}

#[derive(Debug)]
pub(crate) struct SubmitPlan {
    pub(crate) submits: [Vec<SubmitBatch>; 3],
    /// A valid drain order, computed once at compile time.
    pub(crate) order: Vec<SubmitId>,
}

/// Everything that must be applied to one schedule cell before its nodes run.
#[derive(Default)]
struct CellSync {
    waits: Vec<PendingWait>,
    previous_waits: Vec<SlotWait>,
    before_barriers: Barriers,
    first_frame_barriers: Barriers,
    after_barriers: Barriers,
    acquire: bool,
    terminal: bool,
}

impl CellSync {
    fn splits(&self) -> bool {
        !self.waits.is_empty() || self.acquire || self.terminal
    }
}

/// A wait whose source is still a cell; the fold resolves it to a submit.
struct PendingWait {
    source: BatchIndex,
    stage: PipelineStage,
}

/// Group Accesses made on queues `on` accepts with range overlapping with provided range, None means whole image
fn access_types(accesses: &[GroupAccess], range: Option<ImageSubresources>, on: impl Fn(usize) -> bool) -> Vec<AccessType> {
    let mut types: Vec<AccessType> = Vec::new();
    for access in accesses {
        if on(access.queue) && ranges_overlap(access.range, range) && !types.contains(&access.access) {
            types.push(access.access);
        }
    }
    types
}

fn stages(accesses: &[AccessType]) -> PipelineStage {
    accesses.iter().fold(PipelineStage::NONE, |acc, access| acc | access.stage())
}

pub(crate) fn supported_stages(queue: usize) -> PipelineStage {
    let any_queue = PipelineStage::TOP_OF_PIPE | PipelineStage::BOTTOM_OF_PIPE | PipelineStage::ALL_COMMANDS | PipelineStage::HOST | PipelineStage::ALL_TRANSFER | PipelineStage::COPY;
    match QUEUES[queue] {
        QueueType::Graphics => PipelineStage::all(),
        QueueType::Compute => any_queue | PipelineStage::COMPUTE_SHADER | PipelineStage::DRAW_INDIRECT | PipelineStage::ACCELERATION_STRUCTURE_BUILD | PipelineStage::ACCELERATION_STRUCTURE_COPY,
        QueueType::Transfer => any_queue,
    }
}

fn push_slot_wait(slots: &mut Vec<SlotWait>, queue: QueueType, stage: PipelineStage, shared: bool) {
    match slots.iter_mut().find(|slot| slot.queue == queue) {
        Some(existing) => {
            existing.stage |= stage;
            existing.shared |= shared;
        }
        None => slots.push(SlotWait {
            queue,
            stage,
            shared,
        }),
    }
}

fn push_submit(column: &mut Vec<SubmitBatch>, submit: SubmitBatch) -> usize {
    let index = column.len();
    if index > 0 {
        column[index - 1].signals.push(SubmitId {
            queue: submit.queue as usize,
            index,
        });
    }
    column.push(submit);
    index
}

fn derive(timelines: &[Timeline], wave_count: usize) -> Result<Vec<[Option<CellSync>; 3]>, GraphError> {
    let mut cells: Vec<[Option<CellSync>; 3]> = (0..wave_count).map(|_| [None, None, None]).collect();

    for (timeline_index, timeline) in timelines.iter().enumerate() {
        let groups = &timeline.groups;

        // The swapchain must be acquired before the frame's first touch of
        // it, and nothing may be recorded after the present.
        if let Some(present) = groups.last().filter(|last| last.has_present()) {
            let first = groups[0].first_batch();
            cells[first.batch][first.queue].get_or_insert_with(CellSync::default).acquire = true;

            let present_batch = present.first_batch();
            cells[present_batch.batch][present_batch.queue].get_or_insert_with(CellSync::default).terminal = true;
        }

        for (group, dst) in groups.iter().enumerate() {
            let previous = if group == 0 {
                timeline.previous_use
            } else {
                PreviousUse {
                    timeline: timeline_index,
                    group: group - 1,
                    frame: Frame::Current,
                }
            };
            let src = &timelines[previous.timeline].groups[previous.group];

            if previous.timeline == timeline_index && !conflicts(&src.accesses, &dst.accesses) {
                continue;
            }

            let discard = group == 0 && dst.is_write() && (timeline.transient || src.has_present());

            // Work on other queues is ordered by a semaphore wait, so barriers only ever name the
            // accesses made on their own queue
            for dst_queue in dst.queues() {
                for src_queue in src.queues().filter(|&queue| queue != dst_queue) {
                    add_wait(&mut cells, src, src_queue, dst.first(dst_queue), previous.frame, dst.stage_on(dst_queue), timeline.shared);
                }
            }

            match timeline.resource {
                Resource::Image(image) => {
                    // One barrier per view of `dst` that `src` conflicts with, each
                    // naming only the range it transitions.
                    for (view, range) in conflicting_views(src, dst) {
                        // The first queue to touch the view transitions it
                        let anchor = dst.accesses.iter().filter(|access| ranges_overlap(access.range, range)).map(|access| dst.first(access.queue)).min().expect("a conflicting view has an access");

                        let local = access_types(&src.accesses, range, |queue| queue == anchor.queue);
                        let other = access_types(&src.accesses, range, |queue| queue != anchor.queue);
                        let next = access_types(&dst.accesses, range, |queue| queue == anchor.queue);
                        let writes = next.iter().any(|access| access.is_write());
                        let discard = discard && writes;
                        let transition = discard || access_types(&src.accesses, range, |_| true)[0].layout_differs(next[0]);

                        let first_frame = writes.then(|| CompiledImageBarrier {
                            image,
                            view,
                            previous: vec![AccessType::None],
                            next: next.clone(),
                            discard: true,
                        });

                        let mut other_queues: Vec<usize> = src.accesses.iter().filter(|access| access.queue != anchor.queue && ranges_overlap(access.range, range)).map(|access| access.queue).collect();
                        other_queues.sort_unstable();
                        other_queues.dedup();
                        let steady = if other.is_empty() || (!transition && !local.is_empty()) {
                            // only this queue's own accesses need a barrier
                            Some(local)
                        } else if !transition {
                            // same layout, the semaphore wait is all it takes
                            None
                        } else if supported_stages(anchor.queue).contains(stages(&other)) {
                            // Transition here after the wait. The wait has to block the stages the
                            // barrier waits on, or the barrier wouldn't be ordered after it.
                            for &src_queue in &other_queues {
                                let stage = stages(&access_types(&src.accesses, range, |queue| queue == src_queue));
                                add_wait(&mut cells, src, src_queue, anchor, previous.frame, stage, false);
                            }
                            Some([local, other].concat())
                        } else {
                            // This queue can't name the other queue's stages: transition right after the
                            // last use instead, on the queue that ran it, before it signals.
                            let next = access_types(&dst.accesses, range, |_| true);
                            match other_queues[..] {
                                [src_queue] if local.is_empty() && supported_stages(src_queue).contains(stages(&next)) => {
                                    let at = src.last(src_queue);
                                    cells[at.batch][at.queue].get_or_insert_with(CellSync::default).after_barriers.images.push(CompiledImageBarrier {
                                        image,
                                        view,
                                        previous: other,
                                        next,
                                        discard,
                                    });
                                }
                                _ => {
                                    return Err(GraphError::CrossQueueTransition {
                                        resource: timeline.resource,
                                    });
                                }
                            }
                            None
                        };

                        let cell = cells[anchor.batch][anchor.queue].get_or_insert_with(CellSync::default);
                        let steady = steady.filter(|previous| !previous.is_empty() || discard).map(|previous| CompiledImageBarrier {
                            image,
                            view,
                            previous,
                            next: next.clone(),
                            discard,
                        });
                        match previous.frame {
                            Frame::Current => {
                                if let Some(steady) = steady {
                                    cell.before_barriers.images.push(steady.clone());
                                    cell.first_frame_barriers.images.push(steady);
                                }
                            }
                            Frame::Previous => {
                                if let Some(steady) = steady {
                                    cell.before_barriers.images.push(steady);
                                }
                                if let Some(first_frame) = first_frame {
                                    cell.first_frame_barriers.images.push(first_frame);
                                }
                            }
                        }

                        // the other queues using the view wait for the transition
                        for dst_queue in dst.queues().filter(|&queue| queue != anchor.queue) {
                            add_pending_wait(&mut cells, anchor, dst.first(dst_queue), dst.stage_on(dst_queue));
                        }
                    }
                }
                Resource::Buffer(_) | Resource::Tlas(_) | Resource::Blas(_) => {
                    for dst_queue in dst.queues() {
                        let previous_accesses = access_types(&src.accesses, None, |queue| queue == dst_queue);
                        if previous_accesses.is_empty() {
                            continue;
                        }
                        let next = access_types(&dst.accesses, None, |queue| queue == dst_queue);

                        let dst_batch = dst.first(dst_queue);
                        let cell = cells[dst_batch.batch][dst_batch.queue].get_or_insert_with(CellSync::default);
                        cell.before_barriers.add_global(&previous_accesses, &next);
                        // A fresh frame slot records only the first-frame
                        // barriers, so a shared resource's cross-frame
                        // barrier has to be in both: the object it names
                        // was used last frame, whatever slot ran then.
                        if previous.frame == Frame::Current || timeline.shared {
                            cell.first_frame_barriers.add_global(&previous_accesses, &next);
                        }
                    }
                }
            }
        }
    }

    Ok(cells)
}

/// Makes `dst` wait for the last use of `src` on `src_queue`
fn add_wait(cells: &mut [[Option<CellSync>; 3]], src: &AccessGroup, src_queue: usize, dst: BatchIndex, frame: Frame, stage: PipelineStage, shared: bool) {
    match frame {
        Frame::Current => add_pending_wait(cells, src.last(src_queue), dst, stage),
        Frame::Previous => push_slot_wait(&mut cells[dst.batch][dst.queue].get_or_insert_with(CellSync::default).previous_waits, QUEUES[src_queue], stage, shared),
    }
}

fn add_pending_wait(cells: &mut [[Option<CellSync>; 3]], src: BatchIndex, dst: BatchIndex, stage: PipelineStage) {
    debug_assert!(src < dst, "a wait must point forward: {src:?} -> {dst:?}");
    cells[dst.batch][dst.queue].get_or_insert_with(CellSync::default).waits.push(PendingWait {
        source: src,
        stage,
    });
}

fn conflicting_views(src: &AccessGroup, dst: &AccessGroup) -> Vec<(ImageViewRef, Option<ImageSubresources>)> {
    let mut views: Vec<(ImageViewRef, Option<ImageSubresources>)> = Vec::new();

    for access in &dst.accesses {
        let needed = src.accesses.iter().any(|previous| ranges_overlap(previous.range, access.range) && access_conflicts(previous.access, access.access));
        // A whole-image range covers every later range; an equal or wider
        // range already produces the barrier. Two disjoint ranges on the
        // same view must both be kept.
        let covered = views.iter().any(|(_, range)| range.is_none() || *range == access.range || range_contains(*range, access.range));
        if needed && !covered {
            views.push((access.view, access.range));
        }
    }

    views
}

/// Folds the schedule's waves into submits
fn build_submits<'g, R, D>(schedule: &Schedule, nodes: &[NodeDeclaration<'g, R, D>], mut cells: Vec<[Option<CellSync>; 3]>) -> [Vec<SubmitBatch>; 3] {
    let mut submits: [Vec<SubmitBatch>; 3] = std::array::from_fn(|_| Vec::new());
    let mut open: [Option<usize>; 3] = [None; 3];
    let mut submit_of: Vec<[Option<usize>; 3]> = (0..schedule.batches.len()).map(|_| [None; 3]).collect();

    for (wave, wave_nodes) in schedule.batches.iter().enumerate() {
        for queue in 0..3 {
            let members: Vec<usize> = wave_nodes.iter().copied().filter(|&node| nodes[node].queue as usize == queue).collect();
            if members.is_empty() {
                continue;
            }

            let sync = cells[wave][queue].take();
            let split = sync.as_ref().is_some_and(CellSync::splits);
            let exec = ExecutionBatch {
                nodes: members,
                ..Default::default()
            };

            let (index, batch) = match open[queue] {
                Some(index) if !split => {
                    let batch = submits[queue][index].exec_batches.len();
                    submits[queue][index].exec_batches.push(exec);
                    (index, batch)
                }
                _ => {
                    let index = push_submit(
                        &mut submits[queue],
                        SubmitBatch {
                            queue: QUEUES[queue],
                            exec_batches: vec![exec],
                            waits: Vec::new(),
                            previous_waits: Vec::new(),
                            signals: Vec::new(),
                            acquire: false,
                            terminal: false,
                        },
                    );
                    open[queue] = Some(index);
                    (index, 0)
                }
            };
            submit_of[wave][queue] = Some(index);

            if let Some(sync) = sync {
                let terminal = sync.terminal;
                attach_sync(&mut submits, &submit_of, queue, index, batch, sync);
                if terminal {
                    open[queue] = None;
                }
            }
        }
    }

    debug_assert!(cells.iter().flatten().all(|cell| cell.is_none()), "every cell sync was attached");

    submits
}

/// Attaches one cell's sync to the submit and batch that carry it.
fn attach_sync(submits: &mut [Vec<SubmitBatch>; 3], submit_of: &[[Option<usize>; 3]], queue: usize, index: usize, batch: usize, sync: CellSync) {
    let CellSync {
        waits,
        previous_waits,
        before_barriers,
        first_frame_barriers,
        after_barriers,
        acquire,
        terminal,
    } = sync;

    debug_assert!(batch == 0 || (waits.is_empty() && !acquire && !terminal), "waits, acquire and present must start their submit");

    let exec = &mut submits[queue][index].exec_batches[batch];
    exec.before_barriers = before_barriers;
    exec.first_frame_barriers = first_frame_barriers;
    exec.after_barriers = after_barriers;

    submits[queue][index].acquire |= acquire;
    submits[queue][index].terminal |= terminal;
    for slot in previous_waits {
        push_slot_wait(&mut submits[queue][index].previous_waits, slot.queue, slot.stage, slot.shared);
    }

    let target = SubmitId {
        queue,
        index,
    };
    for wait in waits {
        let source = SubmitId {
            queue: wait.source.queue,
            index: submit_of[wait.source.batch][wait.source.queue].expect("a wait source is folded before its destination"),
        };

        match submits[queue][index].waits.iter_mut().find(|wait| wait.source == source) {
            Some(existing) => {
                existing.stage |= wait.stage;
            }
            None => {
                submits[queue][index].waits.push(Wait {
                    source,
                    stage: wait.stage,
                });

                submits[source.queue][source.index].signals.push(target);
            }
        }
    }
}

pub(crate) fn build_submit_plan<'g, R, D>(timelines: &[Timeline], schedule: &Schedule, nodes: &[NodeDeclaration<'g, R, D>]) -> Result<SubmitPlan, GraphError> {
    let cells = derive(timelines, schedule.batches.len())?;
    let submits = build_submits(schedule, nodes, cells);
    let order = drain_order(&submits);

    Ok(SubmitPlan {
        submits,
        order,
    })
}

/// Orders the submits once, so executing a frame only walks a flat list.
fn drain_order(submits: &[Vec<SubmitBatch>; 3]) -> Vec<SubmitId> {
    let mut in_degree: [Vec<usize>; 3] = std::array::from_fn(|queue| vec![0; submits[queue].len()]);
    for column in submits {
        for submit in column {
            for signal in &submit.signals {
                in_degree[signal.queue][signal.index] += 1;
            }
        }
    }

    let mut ready: Vec<SubmitId> = Vec::new();
    for (queue, degrees) in in_degree.iter().enumerate() {
        for (index, degree) in degrees.iter().enumerate() {
            if *degree == 0 {
                ready.push(SubmitId {
                    queue,
                    index,
                });
            }
        }
    }

    let mut order = Vec::with_capacity(ready.len());
    while let Some(id) = ready.pop() {
        order.push(id);

        for &signal in &submits[id.queue][id.index].signals {
            let degree = &mut in_degree[signal.queue][signal.index];
            *degree -= 1;
            if *degree == 0 {
                ready.push(signal);
            }
        }
    }

    debug_assert_eq!(order.len(), submits.iter().map(Vec::len).sum::<usize>(), "plan must be acyclic: every submit drains");
    order
}
