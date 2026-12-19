use std::time::Duration;

use sgpu::*;
use sgpu_examples::*;

const SHADERS_SPV: &[u8] = include_bytes!(env!("SHADERS_SPV"));

#[repr(C)]
#[derive(Clone, Copy)]
struct Vertex {
    position: [f32; 2],
    _pad0: [f32; 2],

    color: [f32; 3],
    _pad1: f32,
}

struct App {
    swapchain: Swapchain,
    veretx_buffer: Buffer,
    pipeline: RasterizationPipeline,
}

impl Application for App {
    fn new(window: &winit::window::Window) -> Self {
        let _ = sgpu_init(&SgpuInititizationInfo::default_from_window(window));

        let size = window.inner_size();
        let swapchain = create_swapchain(
            window,
            &SwapchainDescription {
                format: Format::Rgba16Float,
                frames_in_flight: 1,
                width: size.width,
                height: size.height,
                ..Default::default()
            },
        );

        let raster_pipe = create_rasterization_pipeline(&RasterizationPipelineDescription {
            vertex: ShaderModule {
                spirv: SHADERS_SPV,
                entry: "triangle::triangle_vs",
                specialization_constants: &[SpecializationConstant::u32(0, 1)],
            },
            fragment: ShaderModule {
                spirv: SHADERS_SPV,
                entry: "triangle::triangle_fs",
                ..Default::default()
            },
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            front_face: FrontFace::Clockwise,
            polygon_mode: PolygonMode::Fill,
            depth_stencil: DepthStencilState::DISABLED,
            blend_mode: BlendMode::Opaque,
            outputs: PipelineOutputs {
                color: &[swapchain.format()],
                depth: None,
                stencil: None,
            },
        });

        let buffer = create_buffer(&BufferDescription {
            usage: BufferUsage::STORAGE,
            size: std::mem::size_of::<Vertex>() as u64 * 3,
            memory_type: MemoryType::HostVisible,
        });

        let vertices = buffer_as_slice_mut::<Vertex>(&buffer);

        vertices[0] = Vertex {
            position: [0.0, -0.5],
            _pad0: [0.0; 2],
            color: [1.0, 0.0, 0.0],
            _pad1: 0.0,
        };

        vertices[1] = Vertex {
            position: [0.5, 0.5],
            _pad0: [0.0; 2],
            color: [0.0, 1.0, 0.0],
            _pad1: 0.0,
        };

        vertices[2] = Vertex {
            position: [-0.5, 0.5],
            _pad0: [0.0; 2],
            color: [0.0, 0.0, 1.0],
            _pad1: 0.0,
        };

        App {
            swapchain,
            veretx_buffer: buffer,
            pipeline: raster_pipe,
        }
    }

    fn render(&mut self, window: &winit::window::Window, dt: Duration, time: Duration) {
        let size = window.inner_size();
        if size.width == 0 || size.height == 0 {
            return;
        }

        {
            let vertices = buffer_as_slice_mut::<Vertex>(&self.veretx_buffer);
            let time = time.as_secs_f32();

            let r = time.sin() * 0.5 + 0.5;
            let g = (time + 2.094).sin() * 0.5 + 0.5;
            let b = (time + 4.188).sin() * 0.5 + 0.5;

            vertices[0].color = [r, 0.0, 0.0];
            vertices[1].color = [0.0, g, 0.0];
            vertices[2].color = [0.0, 0.0, b];
        }

        let swapchain_img = match self.swapchain.acquire_image() {
            Ok(image) => image,
            Err(SwapchainError::OutOfDate | SwapchainError::Suboptimal) => {
                self.resize(size.width, size.height);
                return;
            }
            Err(error) => panic!("Failed to acquire swapchain image: {error}"),
        };

        print!("\rFrame time: {}", dt.as_secs_f64() * 1000.0);
        std::io::Write::flush(&mut std::io::stdout()).unwrap();

        let mut recorder = record(QueueType::Graphics);

        recorder.wait_for_swapchain_image(&swapchain_img);

        recorder.image_barrier(&ImageBarrier {
            view: swapchain_img.image().default_view(),
            previous_accesses: &[AccessType::None],
            next_accesses: &[AccessType::ColorAttachmentWrite],
            discard_contents: true,
            ..Default::default()
        });

        recorder.begin_rendering(
            &RenderingBeginInfo {
                render_area: RenderArea {
                    offset: Offset2D { x: 0, y: 0 },
                    extent: Extent2D {
                        width: size.width,
                        height: size.height,
                    },
                },
                color_attachments: &[
                    RenderingAttachment {
                        image_view: swapchain_img.image().default_view(),
                        clear_value: ClearValue::ColorFloat([0.5, 0.8, 0.4, 1.0]),
                        ..Default::default()
                    },
                ],
                ..Default::default()
            },
            |r| {
                r.bind_rasterization_pipeline(&self.pipeline);
                r.push_constants(&self.veretx_buffer.descriptor_index::<Read>());
                r.set_viewport(size.width, size.height);
                r.set_scissor(size.width, size.height);
                r.draw(3, 1, 0, 0);
            },
        );

        recorder.image_barrier(&ImageBarrier {
            view: swapchain_img.image().default_view(),
            previous_accesses: &[AccessType::ColorAttachmentWrite],
            next_accesses: &[AccessType::Present],
            discard_contents: false,
            ..Default::default()
        });

        recorder.signal_present_on_submit(&swapchain_img);

        let _ = submit(&[recorder]);

        match self.swapchain.present(&swapchain_img) {
            Ok(()) if !swapchain_img.is_suboptimal() => {}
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

        self.swapchain.resize(width, height);
    }
}

impl Drop for App {
    fn drop(&mut self) {
        wait_idle();
        destroy_buffer(self.veretx_buffer);
        destroy_rasterization_pipeline(self.pipeline);
    }
}

fn main() {
    run::<App>();
}
