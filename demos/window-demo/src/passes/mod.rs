//! Per-pass demo modules. Each pass owns its renderer resources and UI controls.

mod fxaa;
mod gtao;
mod ssr;

use fxaa_pass_wgpu::FxaaConfig;
use gtao_pass_wgpu::GtaoParams;
use tinim_gui::Ui;

pub(crate) use fxaa::{FxaaControls, FxaaPass};
pub(crate) use gtao::{GtaoControls, GtaoPass};
pub use ssr::SsrRenderSettings;
pub(crate) use ssr::{SsrControls, SsrPass};

/// Which screen-space effect the interactive demo runs on the shared scene.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DemoMode {
    Fxaa,
    Gtao,
    Ssr,
}

impl DemoMode {
    pub const ALL: [DemoMode; 3] = [DemoMode::Fxaa, DemoMode::Gtao, DemoMode::Ssr];

    pub fn label(self) -> &'static str {
        match self {
            DemoMode::Fxaa => "FXAA",
            DemoMode::Gtao => "GTAO",
            DemoMode::Ssr => "SSR",
        }
    }

    pub(crate) fn draw_controls(
        self,
        ui: &mut Ui<'_>,
        fxaa: &mut FxaaControls,
        gtao: &mut GtaoControls,
        ssr: &mut SsrControls,
    ) {
        match self {
            DemoMode::Fxaa => fxaa.draw(ui),
            DemoMode::Gtao => gtao.draw(ui),
            DemoMode::Ssr => ssr.draw(ui),
        }
    }

    pub(crate) fn render_pass(
        self,
        fxaa: &FxaaControls,
        gtao: &GtaoControls,
        ssr: &SsrControls,
    ) -> PassParams {
        match self {
            DemoMode::Fxaa => PassParams::Fxaa(fxaa.config()),
            DemoMode::Gtao => PassParams::Gtao(gtao.params()),
            DemoMode::Ssr => PassParams::Ssr(ssr.settings()),
        }
    }
}

/// Parameters for the active screen-space pass.
#[derive(Clone, Copy, Debug)]
pub enum PassParams {
    Fxaa(FxaaConfig),
    Gtao(GtaoParams),
    Ssr(SsrRenderSettings),
}

impl Default for PassParams {
    fn default() -> Self {
        Self::Fxaa(FxaaConfig::default())
    }
}

impl PassParams {
    pub(crate) fn mode(&self) -> DemoMode {
        match self {
            PassParams::Fxaa(_) => DemoMode::Fxaa,
            PassParams::Gtao(_) => DemoMode::Gtao,
            PassParams::Ssr(_) => DemoMode::Ssr,
        }
    }
}

pub(crate) fn texture_entry(binding: u32, filterable: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

pub(crate) fn sampler_entry(binding: u32, filtering: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(if filtering {
            wgpu::SamplerBindingType::Filtering
        } else {
            wgpu::SamplerBindingType::NonFiltering
        }),
        count: None,
    }
}

pub(crate) fn create_sampler(device: &wgpu::Device, label: &str, filtering: bool) -> wgpu::Sampler {
    let filter = if filtering {
        wgpu::FilterMode::Linear
    } else {
        wgpu::FilterMode::Nearest
    };
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some(label),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: filter,
        min_filter: filter,
        ..Default::default()
    })
}
