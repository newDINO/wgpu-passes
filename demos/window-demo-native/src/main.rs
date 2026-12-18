//! Native winit + wgpu window demo for the wgpu-passes workspace.

use window_demo::App;
use window_demo::winit::event_loop::EventLoop;

fn main() {
    env_logger::init_from_env(env_logger::Env::default().default_filter_or("info"));
    let event_loop = EventLoop::new().unwrap();
    let mut app = App::default();
    event_loop.run_app(&mut app).unwrap();
}
