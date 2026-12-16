//! Normal and roughness input descriptions.

/// The space a normal texture is stored in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormalSpace {
    /// Normal is in camera local space (view space).
    CameraLocalSpace,
    /// Normal is in world space. The renderer transforms it into view space
    /// with the camera view matrix.
    WorldSpace,
}

/// How a normal texture encodes its normals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormalEncoding {
    /// Plain encoding, stored as a signed `vec3f` (e.g. `Rgba16Float`).
    Plain,
    /// Octahedral encoding, stored as a signed `vec2f` in `[-1, 1]` (e.g.
    /// `Rg16Float` or `Rgba8Snorm`).
    ///
    /// ```wgsl
    /// fn encode(n_in: vec3f) -> vec2f {
    ///     let n = n_in / (abs(n_in.x) + abs(n_in.y) + abs(n_in.z));
    ///     var p = n.xy;
    ///     if (n.z < 0.0) {
    ///         p = (1.0 - abs(p.yx)) * select(vec2f(-1.0), vec2f(1.0), p >= vec2f(0.0));
    ///     }
    ///     return p;
    /// }
    /// fn decode(p: vec2f) -> vec3f {
    ///     var n = vec3f(p, 1.0 - abs(p.x) - abs(p.y));
    ///     if (n.z < 0.0) {
    ///         n = vec3f(
    ///             (1.0 - abs(n.yx)) * select(vec2f(-1.0), vec2f(1.0), n.xy >= vec2f(0.0)),
    ///             n.z,
    ///         );
    ///     }
    ///     return normalize(n);
    /// }
    /// ```
    OctahedralSigned,
}

/// The normal texture and its conventions.
pub struct NormalInput<'a> {
    /// The normal texture view.
    pub view: &'a wgpu::TextureView,
    /// How the texture encodes its normals.
    pub encoding: NormalEncoding,
    /// The space the normals are stored in.
    pub space: NormalSpace,
}

/// Which channel of a roughness texture contains the roughness value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoughnessChannel {
    Red,
    Green,
    Blue,
    Alpha,
}

/// The roughness texture and the channel it stores roughness in.
///
/// Roughness is perceptual roughness in `[0, 1]`, applied to GGX samples and
/// to the denoiser's roughness edge stopping.
pub struct RoughnessInput<'a> {
    /// The roughness texture view.
    pub view: &'a wgpu::TextureView,
    /// Channel containing perceptual roughness.
    pub channel: RoughnessChannel,
}

/// Pipeline-time normal settings derived from [`NormalInput`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NormalConfig {
    pub(crate) encoding: NormalEncoding,
    pub(crate) space: NormalSpace,
}

impl NormalConfig {
    pub(crate) fn from_input(input: &NormalInput<'_>) -> Self {
        Self {
            encoding: input.encoding,
            space: input.space,
        }
    }

    /// Value of the `NORMAL_MODE` shader override (1 = plain, 2 = octahedral).
    pub(crate) fn mode(self) -> i32 {
        match self.encoding {
            NormalEncoding::Plain => 1,
            NormalEncoding::OctahedralSigned => 2,
        }
    }

    /// Value of the `NORMAL_SPACE` shader override.
    pub(crate) fn space_override(self) -> i32 {
        match self.space {
            NormalSpace::CameraLocalSpace => 0,
            NormalSpace::WorldSpace => 1,
        }
    }
}

/// Pipeline-time roughness settings derived from the optional roughness input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RoughnessConfig {
    pub(crate) channel: Option<RoughnessChannel>,
}

impl RoughnessConfig {
    pub(crate) fn from_input(input: Option<&RoughnessInput<'_>>) -> Self {
        Self {
            channel: input.map(|input| input.channel),
        }
    }

    /// Value of the `ROUGHNESS_MODE` shader override (0 = constant 0, 1 = texture).
    pub(crate) fn mode(self) -> i32 {
        if self.channel.is_some() { 1 } else { 0 }
    }

    /// Value of the `ROUGHNESS_CHANNEL` shader override.
    pub(crate) fn channel_override(self) -> i32 {
        match self.channel {
            None | Some(RoughnessChannel::Red) => 0,
            Some(RoughnessChannel::Green) => 1,
            Some(RoughnessChannel::Blue) => 2,
            Some(RoughnessChannel::Alpha) => 3,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn configs_map_to_shader_overrides() {
        assert_eq!(
            NormalConfig {
                encoding: NormalEncoding::Plain,
                space: NormalSpace::CameraLocalSpace,
            }
            .mode(),
            1
        );
        assert_eq!(
            NormalConfig {
                encoding: NormalEncoding::OctahedralSigned,
                space: NormalSpace::WorldSpace,
            }
            .space_override(),
            1
        );
        assert_eq!(
            RoughnessConfig {
                channel: Some(RoughnessChannel::Green)
            }
            .channel_override(),
            1
        );
        assert_eq!(RoughnessConfig { channel: None }.mode(), 0);
    }
}
