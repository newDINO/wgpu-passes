//! Shared interactive window demo for the wgpu-passes workspace.
//!
//! This library crate contains the shared winit + wgpu application loop, the
//! screen-space pass renderer and the tinim-gui control panel. The
//! `window-demo-native` crate wraps it in an executable and `window-demo-web`
//! exposes it as a WebAssembly `cdylib`.

mod app;
mod camera;
mod passes;
mod renderer;
mod ui;

pub use app::{App, AppInner};
pub use camera::OrbitCamera;
pub use passes::{DemoMode, PassParams, SsrRenderSettings};
pub use renderer::{DemoRenderer, RenderParams};
pub use tinim_winit::winit;
pub use ui::Demo;
