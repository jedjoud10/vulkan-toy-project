#![allow(unsafe_op_in_unsafe_fn)]
#![allow(unused_variables)]
#![allow(dead_code)]


mod debug;
mod device;
mod input;
mod instance;
mod player;
mod physical_device;
mod pipeline;
mod swapchain;
mod buffer;
mod utils;
mod renderer;
mod skybox;
mod others;
mod render_targets_data;
mod submission_slot;
mod samplers;
mod query_pools;
mod material;
mod texture;
mod octree;
mod debug_text;
mod ray_tracing;
mod texture_3d;
mod shader_compiler;
mod scene;
mod terrain;
mod model;
mod camera;
mod vehicle;
mod context;
mod statistics;
mod task_graph;
mod timeline_semaphore;
mod assets;
mod flycam;
mod movement;

use clap::Parser;
use std::ops::ControlFlow;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::WindowId;
// use renderer::InternalApp;


#[derive(clap::Parser, Clone, Debug)]
#[command(about = "Vulkan Experiments", long_about = None)]
struct Args {
    /// Factor to use to decrease the screen resolution
    #[arg(long, short, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..=4))]
    downscale_factor: u32,

    /// Setting to start in fullscreen from the start. This can be toggled in-game using F5
    #[arg(long, short, default_value_t = false)]
    fullscreen: bool,

    /// Enable validation layers and debug stuff even when debug_assertions are disabled
    #[arg(long, short, default_value_t = false)]
    validate: bool,

    /// Use a readback buffer to capture some performance queries from the shaders
    /// This does incur a performance hit (1-2ms extra, at least on my hardware)
    /// I'm writing the data to the buffer in the shader very inefficiently. Just used for quick profiling.
    #[arg(long, short, action = clap::ArgAction::SetFalse, default_value_t = true)]
    readback_performance_queries: bool,
    
    /// If on Linux, force winit to use X11 instead of Wayland
    #[arg(long, default_value_t = false)]
    x11: bool,

    /// Number of frames in flight to use. Set to 1 to basically disable frames in flight
    #[arg(long, default_value_t = 3, value_parser = clap::value_parser!(u32).range(1..=6))]
    frames_in_flight: u32,
    
    /// Log gpu-allocator leaks on shutdown/panic
    #[arg(long, default_value_t = false)]
    log_alloc_leaks: bool
}

use crate::renderer::InternalApp;
struct App {
    internal: Option<InternalApp>,
    args: Option<Args>,
    start: Instant,
    last: Instant,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        unsafe {
            self.internal = Some(InternalApp::new(event_loop, self.args.take().unwrap()));
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => unsafe {
                event_loop.exit();
                self.internal.take().unwrap().destroy();
            },
            WindowEvent::RedrawRequested => unsafe {
                let inner = self.internal.as_mut().unwrap();
                let new = Instant::now();
                let elapsed = (new - self.start).as_secs_f32();
                let delta = (new - self.last).as_secs_f32();

                if let ControlFlow::Break(_) = inner.pre_render(delta) {
                    event_loop.exit();
                    self.internal.take().unwrap().destroy();
                    return;
                }

                inner.window.request_redraw();
                inner.render(delta, elapsed);
                self.last = new;
                input::update(&mut inner.input);
            },
            WindowEvent::Resized(_) => {
                let inner = self.internal.as_mut().unwrap();
                inner.was_resized = true;
            },

            // This is horrid...
            _ => {
                let inner = self.internal.as_mut().unwrap();
                input::window_event(&mut inner.input, &event);
            }
        }
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: winit::event::DeviceId,
        event: winit::event::DeviceEvent,
    ) {
        let inner = self.internal.as_mut().unwrap();
        input::device_event(&mut inner.input, &event);
    }
}

pub fn main() {
    let args = Args::parse();
    env_logger::Builder::from_default_env()
        .filter_level(log::LevelFilter::Debug)
        .parse_default_env()
        .format_timestamp_millis()
        .format_file(true)
        .format_line_number(true)
        .init();

    unsafe {
        std::env::set_var("MESA_EXPERIMENTAL", "hic");

        // what EVER you fucking do, do NOT enable MESA_VK_TRACE. this shit fries your GPU bro. don't do it bro
        // std::env::set_var("MESA_VK_TRACE", "rgp");
        // std::env::set_var("MESA_VK_TRACE_TRIGGER", "/tmp/trigger");
    }

    // https://github.com/rust-windowing/winit/issues/4327
    let mut builder = EventLoop::builder();
    let mut reference = &mut builder;
    
    {
            use winit::platform::wayland::EventLoopBuilderExtWayland;
            use winit::platform::x11::EventLoopBuilderExtX11;   
        
            if args.x11 {
                reference = reference.with_x11()
            } else {
                reference = reference.with_wayland()
            }
        };

    let event_loop = reference.build().unwrap();

    let mut app = App {
        start: Instant::now(),
        last: Instant::now(),
        internal: None,
        args: Some(args),
    };
    event_loop.run_app(&mut app).unwrap();
}
