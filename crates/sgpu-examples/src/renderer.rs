use std::time::Duration;

use glam::{Mat4, Vec3, camera::rh};
use sgpu::*;
use sgpu_examples::*;
use sgpu_taskgraph::*;

const SHADERS_SPV: &[u8] = include_bytes!(env!("SHADERS_SPV"));

#[repr(C)]
#[derive(Clone, Copy)]
struct ScenePushConstants {
    texture: SampledImageId,
    sampler: SamplerId,
    mvp: [f32; 16],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PostPushConstants {
    hdr: SampledImageId,
    sampler: SamplerId,
}

struct Res {
    hdr: PassImageId,
    depth: PassImageId,
    swapchain: PassImageId,
}

struct Frame {
    extent: Extent2D,
    mvp: [f32; 16],
}

struct SceneConfig {
    pipeline: RasterizationPipeline,
    texture: Image,
    sampler: Sampler,
}

struct Scene {
    hdr: PassImageView<access::ColorWrite>,
    depth: PassImageView<access::DepthWrite>,
    pipeline: RasterizationPipeline,
    texture: SampledImageId,
    sampler: SamplerId,
}

impl Node<Res, Frame> for Scene {
    const QUEUE: QueueType = QueueType::Graphics;
    type Config = SceneConfig;

    fn declare(res: &Res, config: &SceneConfig, w: &mut NodeWriter) -> Self {
        Scene {
            hdr: w.default_view(res.hdr),
            depth: w.default_view(res.depth),
            pipeline: config.pipeline,
            texture: config.texture.default_view().sampled_id(),
            sampler: config.sampler.descriptor_index(),
        }
    }

    fn execute(&self, data: &Frame, ctx: &mut ExecutionContext<'_>) {
        let hdr = ctx.view(self.hdr);
        let depth = ctx.view(self.depth);

        ctx.cmd().begin_rendering(
            &RenderingBeginInfo {
                render_area: RenderArea {
                    offset: Offset2D { x: 0, y: 0 },
                    extent: data.extent,
                },
                color_attachments: &[
                    RenderingAttachment {
                        image_view: hdr,
                        clear_value: ClearValue::ColorFloat([0.08, 0.08, 0.1, 1.0]),
                        ..Default::default()
                    },
                ],
                depth_attachment: Some(RenderingAttachment {
                    image_view: depth,
                    clear_value: ClearValue::DepthStencil {
                        depth: 1.0,
                        stencil: 0,
                    },
                    ..Default::default()
                }),
                ..Default::default()
            },
            |r| {
                r.bind_rasterization_pipeline(&self.pipeline);
                r.push_constants(&ScenePushConstants {
                    texture: self.texture,
                    sampler: self.sampler,
                    mvp: data.mvp,
                });
                r.set_viewport(data.extent.width, data.extent.height);
                r.set_scissor(data.extent.width, data.extent.height);
                r.draw(36, 1, 0, 0);
            },
        );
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
    const QUEUE: QueueType = QueueType::Graphics;
    type Config = PostConfig;

    fn declare(res: &Res, config: &PostConfig, w: &mut NodeWriter) -> Self {
        Post {
            swapchain: w.default_view(res.swapchain),
            hdr: w.default_view(res.hdr),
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
                depth_attachment: None,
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
    texture: Image,
    sampler: Sampler,
    scene_pipeline: RasterizationPipeline,
    post_pipeline: RasterizationPipeline,
}

impl Application for App {
    fn new(window: &winit::window::Window) -> Self {
        let _ = sgpu_init(&SgpuInititizationInfo::default_from_window(window));

        let size = window.inner_size();
        let swapchain = create_swapchain(
            window,
            &SwapchainDescription {
                format: Format::Rgba16Float,
                frames_in_flight: 3,
                width: size.width,
                height: size.height,
                ..Default::default()
            },
        );

        let scene_pipeline = create_rasterization_pipeline(&RasterizationPipelineDescription {
            vertex: ShaderModule {
                spirv: SHADERS_SPV,
                entry: "cube::cube_vs",
                ..Default::default()
            },
            fragment: ShaderModule {
                spirv: SHADERS_SPV,
                entry: "cube::cube_fs",
                ..Default::default()
            },
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            front_face: FrontFace::CounterClockwise,
            polygon_mode: PolygonMode::Fill,
            depth_stencil: DepthStencilState::default(),
            blend_mode: BlendMode::Opaque,
            outputs: PipelineOutputs {
                color: &[Format::Rgba16Float],
                depth: Some(Format::D32Float),
                stencil: None,
            },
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
                color: &[swapchain.format()],
                depth: None,
                stencil: None,
            },
        });

        let texture = create_moss_texture();
        let sampler = create_sampler(&SamplerDescription {
            filter: FilterMode::Nearest,
            ..Default::default()
        });

        let mut graph = TaskGraph::new(swapchain.frame_count());

        let res = Res {
            swapchain: graph.add_image(Image::default()),
            hdr: graph.create_persistent_image(
                &ImageDescription {
                    usage: ImageUsage::COLOR_ATTACHMENT | ImageUsage::SAMPLED,
                    format: Format::Rgba16Float,
                    extent: Extent3D {
                        width: size.width,
                        height: size.height,
                        depth: 1,
                    },
                    memory_type: MemoryType::DeviceLocal,
                    ..Default::default()
                },
                true,
            ),
            depth: graph.create_persistent_image(
                &ImageDescription {
                    usage: ImageUsage::DEPTH_STENCIL_ATTACHMENT,
                    format: Format::D32Float,
                    extent: Extent3D {
                        width: size.width,
                        height: size.height,
                        depth: 1,
                    },
                    memory_type: MemoryType::DeviceLocal,
                    ..Default::default()
                },
                true,
            ),
        };
        graph.add_node::<Scene>(SceneConfig {
            pipeline: scene_pipeline,
            texture,
            sampler,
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
            texture,
            sampler,
            scene_pipeline,
            post_pipeline,
        }
    }

    fn render(&mut self, window: &winit::window::Window, _dt: Duration, time: Duration) {
        let size = window.inner_size();
        if size.width == 0 || size.height == 0 {
            return;
        }

        let aspect = size.width as f32 / size.height.max(1) as f32;

        let rotation = Mat4::from_rotation_y(time.as_secs_f32() * 0.7) * Mat4::from_rotation_x(time.as_secs_f32() * 0.4);
        let view = rh::view::look_at_mat4(Vec3::new(2.5, 2.0, 3.5), Vec3::ZERO, Vec3::Y);
        let projection = rh::proj::vulkan::perspective(45.0_f32.to_radians(), aspect, 0.1, 100.0);
        let mvp = projection * view * rotation;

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
                mvp: mvp.to_cols_array(),
            },
            Some(&acquired),
            &[],
        );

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

        self.graph.resize(width, height);
        self.swapchain.resize(width, height);
    }
}

impl Drop for App {
    fn drop(&mut self) {
        wait_idle();
        destroy_image(self.texture);
        destroy_sampler(self.sampler);
        destroy_rasterization_pipeline(self.scene_pipeline);
        destroy_rasterization_pipeline(self.post_pipeline);
    }
}

fn main() {
    run::<App>();
}
