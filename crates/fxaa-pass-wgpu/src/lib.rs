#![forbid(unsafe_code)]

mod config;
mod renderer;

pub use config::{FxaaConfig, FxaaQuality};
pub use renderer::FxaaRenderer;
