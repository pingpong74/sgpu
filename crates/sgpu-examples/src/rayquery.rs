use std::time::Duration;

use glam::{Mat4, Vec3};
use sgpu::*;
use sgpu_examples::*;
use sgpu_taskgraph::*;
use shaders::rayquery::PushConstants;

const SHADERS_SPV: &[u8] = include_bytes!(env!("SHADERS_SPV"));
const SHADERS_SPV_RAYQUERY: &[u8] = include_bytes!(env!("SHADERS_SPV_RAYQUERY"));

const FOV_SCALE: f32 = 0.41421356; // tan(45° / 2)
const CAMERA_ORIGIN: [f32; 3] = [0.0, 2.4, -5.6];
const CAMERA_FORWARD: [f32; 3] = [0.0, -0.306, 0.952];

/// One cube BLAS, instanced as a static floor slab (instance 0) plus this
/// many cubes turning on the spot — the TLAS is refitted every frame.
const CUBE_COUNT: usize = 6;
const INSTANCE_COUNT: usize = CUBE_COUNT + 1;
const CUBE_HALF: f32 = 0.5;

#[repr(C)]
#[derive(Clone, Copy)]
struct Vertex {
    position: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PostPushConstants {
    hdr: SampledImageId,
    sampler: SamplerId,
}

/// The graph's resources: everything the nodes touch by id.
struct Res {
    output: PassImageId,
    swapchain: PassImageId,
    /// Graph owned and persistent: one buffer per frame slot, resolved to
    /// the current slot's copy inside `Refit`.
    instances: PassBufferId,
    tlas_scratch: PassBufferId,
    /// Registered, not owned: the graph orders the AS objects themselves.
    tlas: PassTlasId,
    blas: PassBlasId,
}

struct Frame {
    extent: Extent2D,
    /// Seconds since start; drives the cube rotations.
    time: f32,
    /// The TLAS has never been built: `Refit` builds it from scratch this
    /// frame and refits it (`TlasBuild::Update`) on every frame after.
    fresh_tlas: bool,
}

struct Refit {
    tlas: PassTlas<access::AccelerationStructureBuildReadWrite>,
    blas: PassBlas<access::AccelerationStructureBuildRead>,
    instances: PassBuffer<access::AccelerationStructureBuildInputRead>,
    scratch: PassBuffer<access::AccelerationStructureBuildReadWrite>,
}

impl Node<Res, Frame> for Refit {
    type Config = ();

    fn declare(res: &Res, _: &(), w: &mut NodeWriter) -> Self {
        Refit {
            tlas: w.tlas(res.tlas),
            blas: w.blas(res.blas),
            instances: w.buffer(res.instances),
            scratch: w.buffer(res.tlas_scratch),
        }
    }

    fn execute(&self, data: &Frame, ctx: &mut ExecutionContext<'_>) {
        let tlas = ctx.tlas(self.tlas);
        let blas = ctx.blas(self.blas);
        let instances = ctx.buffer(self.instances);
        let scratch = ctx.buffer(self.scratch);

        // The graph owns the instance buffers, so this frame's records are
        // filled in here, immediately before the build that reads them.
        write_instances(&instances, &instance_records(blas, data.time));

        // Nothing in the graph has written these bytes since the last build
        // read them, so this host fill is the write the build must see.
        ctx.cmd().global_barrier(&GlobalBarrier {
            previous_accesses: &[AccessType::HostWrite],
            next_accesses: &[AccessType::AccelerationStructureBuildInputRead],
        });

        // The first frame builds the TLAS from scratch; from then on the
        // cubes only turn, so the build reads the previous TLAS back and
        // refits it in place. The graph orders that read against the trace
        // below and this write against the previous frame's build.
        let mode = if data.fresh_tlas {
            TlasBuild::Build(tlas)
        } else {
            TlasBuild::Update {
                src: tlas,
                dst: tlas,
            }
        };
        ctx.cmd().build_tlas(mode, instances, INSTANCE_COUNT as u32, scratch);
    }
}

struct TraceConfig {
    pipeline: ComputePipeline,
}

struct Trace {
    output: PassImageView<access::ComputeWrite>,
    instances: PassBuffer<access::ComputeRead>,
    tlas: PassTlas<access::ComputeShaderAccelerationStructureRead>,
    pipeline: ComputePipeline,
}

impl Node<Res, Frame> for Trace {
    type Config = TraceConfig;

    fn declare(res: &Res, config: &TraceConfig, w: &mut NodeWriter) -> Self {
        Trace {
            output: w.default_view(res.output),
            instances: w.buffer(res.instances),
            // The TLAS the shader traces out of. Declared so the graph
            // orders the refit's build write against the read below (they
            // can even land on different queues).
            tlas: w.tlas(res.tlas),
            pipeline: config.pipeline,
        }
    }

    fn execute(&self, data: &Frame, ctx: &mut ExecutionContext<'_>) {
        let extent = data.extent;
        let output = ctx.storage_id(self.output);
        let instances = ctx.descriptor_index(self.instances);
        let tlas = ctx.tlas(self.tlas).descriptor_index();

        ctx.cmd().bind_compute_pipeline(&self.pipeline);
        ctx.cmd().push_constants(&PushConstants {
            output,
            tlas,
            instances,
            width: extent.width,
            height: extent.height,
            origin: CAMERA_ORIGIN,
            forward: CAMERA_FORWARD,
            fov_scale: FOV_SCALE,
        });
        ctx.cmd().dispatch((extent.width + 7) / 8, (extent.height + 7) / 8, 1);
    }
}

struct PostConfig {
    pipeline: RasterizationPipeline,
    sampler: Sampler,
}

struct Post {
    swapchain: PassImageView<access::ColorWrite>,
    hdr: PassImageView<access::FragmentSampledRead>,
    pipeline: RasterizationPipeline,
    sampler: SamplerId,
}

impl Node<Res, Frame> for Post {
    type Config = PostConfig;

    fn declare(res: &Res, config: &PostConfig, w: &mut NodeWriter) -> Self {
        Post {
            swapchain: w.default_view(res.swapchain),
            hdr: w.default_view(res.output),
            pipeline: config.pipeline,
            sampler: config.sampler.descriptor_index(),
        }
    }

    fn execute(&self, data: &Frame, ctx: &mut ExecutionContext<'_>) {
        let swapchain = ctx.view(self.swapchain);
        let hdr = ctx.sampled_id(self.hdr);
        let extent = data.extent;

        ctx.cmd().begin_rendering(
            &RenderingBeginInfo {
                render_area: RenderArea {
                    offset: Offset2D { x: 0, y: 0 },
                    extent,
                },
                color_attachments: &[
                    RenderingAttachment {
                        image_view: swapchain,
                        clear_value: ClearValue::ColorFloat([0.0, 0.0, 0.0, 1.0]),
                        ..Default::default()
                    },
                ],
                ..Default::default()
            },
            |r| {
                r.bind_rasterization_pipeline(&self.pipeline);
                r.push_constants(&PostPushConstants {
                    hdr,
                    sampler: self.sampler,
                });
                r.set_viewport(extent.width, extent.height);
                r.set_scissor(extent.width, extent.height);
                r.draw(3, 1, 0, 0);
            },
        );
    }
}

struct App {
    swapchain: Swapchain,
    graph: TaskGraph<'static, Res, Frame>,
    res: Res,

    vertex_buffer: Buffer,
    index_buffer: Buffer,

    blas: Blas,
    blas_storage: Buffer,
    blas_scratch: Buffer,

    tlas: Tlas,
    tlas_storage: Buffer,
    tlas_scratch: Buffer,
    /// False until the graph's `Refit` node has built the TLAS on the
    /// first frame; it refits from then on.
    tlas_built: bool,

    sampler: Sampler,
    compute_pipeline: ComputePipeline,
    post_pipeline: RasterizationPipeline,
}

/// The instance records for one frame: the floor slab never moves, each
/// cube turns about its own centre with its own phase.
fn instance_records(blas: Blas, time: f32) -> Vec<BlasInstance> {
    let mut records = Vec::with_capacity(INSTANCE_COUNT);

    // The same cube, scaled flat into a slab whose top face sits at y = 0.
    let slab = Mat4::from_translation(Vec3::new(0.0, -0.5, 0.0)) * Mat4::from_scale(Vec3::new(14.0, 0.2, 14.0));
    records.push(BlasInstance {
        transform: transform_of(slab),
        custom_index: 0,
        ..BlasInstance::new(blas)
    });

    for index in 0..CUBE_COUNT {
        let phase = index as f32 * (std::f32::consts::TAU / CUBE_COUNT as f32);
        let center = Vec3::new(phase.cos() * 2.6, CUBE_HALF, phase.sin() * 2.6);
        let spin = Mat4::from_rotation_y(time * (0.5 + index as f32 * 0.13) + phase * 3.0) * Mat4::from_rotation_x(time * 0.37 + index as f32);
        records.push(BlasInstance {
            transform: transform_of(Mat4::from_translation(center) * spin),
            custom_index: index as u32 + 1,
            ..BlasInstance::new(blas)
        });
    }

    records
}

/// A `VkTransformMatrixKHR`: three row-major rows of the affine matrix,
/// the translation in each row's fourth component.
fn transform_of(m: Mat4) -> [f32; 12] {
    let c = m.to_cols_array();
    [
        c[0], c[4], c[8], c[12], c[1], c[5], c[9], c[13], c[2], c[6], c[10], c[14],
    ]
}

fn write_instances(buffer: &Buffer, records: &[BlasInstance]) {
    let dst = buffer_as_slice_mut::<u8>(buffer);
    for (index, record) in records.iter().enumerate() {
        let start = index * BLAS_INSTANCE_SIZE as usize;
        dst[start..start + BLAS_INSTANCE_SIZE as usize].copy_from_slice(&record.bytes());
    }
}

impl Application for App {
    fn new(window: &winit::window::Window) -> Self {
        let _ = sgpu_init(&SgpuInititizationInfo {
            ray_tracing: true,
            ..SgpuInititizationInfo::default_from_window(window)
        });

        let size = window.inner_size();
        let width = size.width.max(1);
        let height = size.height.max(1);

        let swapchain = create_swapchain(
            window,
            &SwapchainDescription {
                format: Format::Rgba16Float,
                frames_in_flight: 2,
                width: size.width,
                height: size.height,
                ..Default::default()
            },
        );

        // One cube, built once; every instance in the scene is this BLAS.
        let h = CUBE_HALF;
        let vertices = [
            Vertex {
                position: [-h, -h, -h],
            },
            Vertex {
                position: [h, -h, -h],
            },
            Vertex {
                position: [h, h, -h],
            },
            Vertex {
                position: [-h, h, -h],
            },
            Vertex {
                position: [-h, -h, h],
            },
            Vertex {
                position: [h, -h, h],
            },
            Vertex {
                position: [h, h, h],
            },
            Vertex {
                position: [-h, h, h],
            },
        ];
        // Six faces, two primitives each, wound outwards; the shader picks
        // the face normal out of `primitive_index / 2` in the same order.
        let indices: [u32; 36] = [
            // +X
            1, 2, 6, 1, 6, 5, // -X
            0, 4, 7, 0, 7, 3, // +Y
            3, 7, 6, 3, 6, 2, // -Y
            0, 1, 5, 0, 5, 4, // +Z
            4, 5, 6, 4, 6, 7, // -Z
            0, 3, 2, 0, 2, 1,
        ];

        let vertex_buffer = create_buffer(&BufferDescription {
            usage: BufferUsage::ACCELERATION_STRUCTURE_BUILD_INPUT,
            size: std::mem::size_of_val(&vertices) as u64,
            memory_type: MemoryType::HostVisible,
        });
        buffer_as_slice_mut::<Vertex>(&vertex_buffer).copy_from_slice(&vertices);

        let index_buffer = create_buffer(&BufferDescription {
            usage: BufferUsage::ACCELERATION_STRUCTURE_BUILD_INPUT,
            size: std::mem::size_of_val(&indices) as u64,
            memory_type: MemoryType::HostVisible,
        });
        buffer_as_slice_mut::<u32>(&index_buffer).copy_from_slice(&indices);

        let blas_sizes = blas_build_sizes(&BlasBuildSizesDescription {
            geometries: &[
                BlasGeometryType::Triangles {
                    vertex_format: Format::Rgb32Float,
                    vertex_stride: std::mem::size_of::<Vertex>() as u32,
                    index_type: IndexType::Uint32,
                    primitive_count: (indices.len() / 3) as u32,
                    max_vertex: vertices.len() as u32 - 1,
                    flags: GeometryFlags::OPAQUE,
                },
            ],
            flags: AccelerationStructureFlags::PREFER_FAST_TRACE,
        });

        let blas_storage = create_buffer(&BufferDescription {
            usage: BufferUsage::ACCELERATION_STRUCTURE_STORAGE,
            size: blas_sizes.as_size,
            memory_type: MemoryType::DeviceLocal,
        });
        let blas_scratch = create_buffer(&BufferDescription {
            usage: BufferUsage::STORAGE,
            size: blas_sizes.scratch_size,
            memory_type: MemoryType::DeviceLocal,
        });

        let blas = create_blas(&BlasDescription {
            geometries: &[
                BlasGeometry::Triangles {
                    vertex_buffer,
                    vertex_buffer_offset: 0,
                    vertex_format: Format::Rgb32Float,
                    vertex_stride: std::mem::size_of::<Vertex>() as u32,
                    vertex_count: vertices.len() as u32,
                    index_buffer: Some((index_buffer, 0)),
                    index_type: IndexType::Uint32,
                    primitive_count: (indices.len() / 3) as u32,
                    transform: None,
                    flags: GeometryFlags::OPAQUE,
                },
            ],
            flags: AccelerationStructureFlags::PREFER_FAST_TRACE,
            buffer: blas_storage,
            offset: 0,
        });

        let tlas_sizes = tlas_build_sizes(&TlasBuildSizesDescription {
            max_instances: INSTANCE_COUNT as u32,
            flags: AccelerationStructureFlags::PREFER_FAST_TRACE | AccelerationStructureFlags::ALLOW_UPDATE,
        });

        let tlas_storage = create_buffer(&BufferDescription {
            usage: BufferUsage::ACCELERATION_STRUCTURE_STORAGE,
            size: tlas_sizes.as_size,
            memory_type: MemoryType::DeviceLocal,
        });
        let tlas_scratch = create_buffer(&BufferDescription {
            usage: BufferUsage::STORAGE,
            size: tlas_sizes.scratch_size,
            memory_type: MemoryType::DeviceLocal,
        });

        let tlas_description = TlasDescription {
            buffer: tlas_storage,
            max_instances: INSTANCE_COUNT as u32,
            flags: AccelerationStructureFlags::PREFER_FAST_TRACE | AccelerationStructureFlags::ALLOW_UPDATE,
            offset: 0,
        };
        let tlas = create_tlas(&tlas_description);

        let mut cmd = record(QueueType::Graphics);
        // The geometry buffers were just filled from the host, and this is
        // the first use of the BLAS the graph will read.
        cmd.global_barrier(&GlobalBarrier {
            previous_accesses: &[AccessType::HostWrite],
            next_accesses: &[
                AccessType::AccelerationStructureBuildInputRead,
                AccessType::AccelerationStructureBuildRead,
                AccessType::AccelerationStructureBuildWrite,
            ],
        });
        cmd.build_blas(BlasBuild::Build(blas), blas_scratch);
        wait(submit(&[cmd]));

        let sampler = create_sampler(&SamplerDescription {
            filter: FilterMode::Linear,
            ..Default::default()
        });

        let compute_pipeline = create_compute_pipeline(&ShaderModule {
            spirv: SHADERS_SPV_RAYQUERY,
            entry: "rayquery::rayquery_cs",
            ..Default::default()
        });

        let post_pipeline = create_rasterization_pipeline(&RasterizationPipelineDescription {
            vertex: ShaderModule {
                spirv: SHADERS_SPV,
                entry: "post::post_vs",
                ..Default::default()
            },
            fragment: ShaderModule {
                spirv: SHADERS_SPV,
                entry: "post::post_fs",
                ..Default::default()
            },
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            front_face: FrontFace::CounterClockwise,
            polygon_mode: PolygonMode::Fill,
            depth_stencil: DepthStencilState::DISABLED,
            blend_mode: BlendMode::Opaque,
            outputs: PipelineOutputs {
                // The surface may have fallen back from the requested
                // RGBA16F, and the pipeline has to match what it got.
                color: &[swapchain.format()],
                depth: None,
                stencil: None,
            },
        });

        let mut graph = TaskGraph::new(swapchain.frame_count());
        let res = Res {
            swapchain: graph.add_image(Image::default()),
            output: graph.create_persistent_image(
                &ImageDescription {
                    usage: ImageUsage::STORAGE | ImageUsage::SAMPLED,
                    format: Format::Rgba8Unorm,
                    extent: Extent3D {
                        width,
                        height,
                        depth: 1,
                    },
                    memory_type: MemoryType::DeviceLocal,
                    ..Default::default()
                },
                true,
            ),
            instances: graph.create_persistent_buffer(&BufferDescription {
                usage: BufferUsage::STORAGE | BufferUsage::ACCELERATION_STRUCTURE_BUILD_INPUT,
                size: BLAS_INSTANCE_SIZE * INSTANCE_COUNT as u64,
                memory_type: MemoryType::HostVisible,
            }),
            tlas_scratch: graph.add_buffer(tlas_scratch),
            tlas: graph.add_tlas(tlas),
            blas: graph.add_blas(blas),
        };
        graph.add_node::<Refit>(());
        graph.add_node::<Trace>(TraceConfig {
            pipeline: compute_pipeline,
        });
        graph.add_node::<Post>(PostConfig {
            pipeline: post_pipeline,
            sampler,
        });
        graph.present_target(res.swapchain);
        graph.compile(&res).expect("Failed to compile graph");

        App {
            swapchain,
            graph,
            res,
            vertex_buffer,
            index_buffer,
            blas_storage,
            blas_scratch,
            blas,
            tlas,
            tlas_storage,
            tlas_scratch,
            tlas_built: false,
            sampler,
            compute_pipeline,
            post_pipeline,
        }
    }

    fn render(&mut self, window: &winit::window::Window, _: Duration, time: Duration) {
        let size = window.inner_size();
        if size.width == 0 || size.height == 0 {
            return;
        }

        let acquired = match self.swapchain.acquire_image() {
            Ok(image) => image,
            Err(SwapchainError::OutOfDate | SwapchainError::Suboptimal) => {
                self.resize(size.width, size.height);
                return;
            }
            Err(error) => panic!("Failed to acquire swapchain image: {error}"),
        };

        self.graph.set_image(self.res.swapchain, acquired.image());

        let _ = self.graph.execute(
            &Frame {
                extent: Extent2D {
                    width: size.width,
                    height: size.height,
                },
                time: time.as_secs_f32(),
                fresh_tlas: !self.tlas_built,
            },
            Some(&acquired),
            &[],
        );
        self.tlas_built = true;

        match self.swapchain.present(&acquired) {
            Ok(()) if !acquired.is_suboptimal() => {}
            Ok(()) | Err(SwapchainError::OutOfDate | SwapchainError::Suboptimal) => {
                self.resize(size.width, size.height);
            }
            Err(error) => panic!("Failed to present swapchain image: {error}"),
        }
    }

    fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }

        // The graph owns the HDR output image and holds views of the old
        // swapchain images; drop them before the swapchain destroys those
        // images, then follow the new extent.
        self.graph.resize(width, height);
        self.swapchain.resize(width, height);
    }
}

impl Drop for App {
    fn drop(&mut self) {
        wait_idle();

        destroy_blas(self.blas);
        destroy_tlas(self.tlas);

        destroy_buffer(self.vertex_buffer);
        destroy_buffer(self.index_buffer);
        destroy_buffer(self.blas_storage);
        destroy_buffer(self.blas_scratch);
        destroy_buffer(self.tlas_storage);
        destroy_buffer(self.tlas_scratch);

        destroy_sampler(self.sampler);
        destroy_compute_pipeline(self.compute_pipeline);
        destroy_rasterization_pipeline(self.post_pipeline);
    }
}

fn main() {
    run::<App>();
}
