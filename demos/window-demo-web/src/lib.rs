#![cfg(target_arch = "wasm32")]

//! WebAssembly entry point for the wgpu-passes window demo.
//!
//! `index.html` provides the full-page `#wgpu-passes-canvas` element that winit renders into. Build
//! with `wasm-pack build --target web`; the page loads the generated `pkg/window_demo_web.js`.

use wasm_bindgen::prelude::*;
use window_demo::App;
use window_demo::winit::event_loop::EventLoop;
use window_demo::winit::platform::web::EventLoopExtWebSys;

#[wasm_bindgen(start)]
pub fn start() {
    console_error_panic_hook::set_once();
    console_log::init_with_level(log::Level::Info).expect("failed to initialize the logger");
    let event_loop = EventLoop::new().expect("failed to create the winit event loop");
    event_loop.spawn_app(App::default());
}
