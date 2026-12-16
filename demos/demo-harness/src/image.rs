//! Texture readback and image file output shared by the demos.

use std::fs::File;
use std::io::BufWriter;
use std::path::Path;

/// Tightly packed RGBA8 image returned from GPU readback.
pub struct RgbaImage {
    pub width: u32,
    pub height: u32,
    /// `width * height * 4` bytes, tightly packed with no row padding.
    pub pixels: Vec<u8>,
}

impl RgbaImage {
    pub fn save_bmp(&self, path: impl AsRef<Path>) -> std::io::Result<()> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }

        let (width, height) = (self.width, self.height);
        let row_size = (width * 3).div_ceil(4) * 4;
        let file_size = 54 + row_size * height;
        let mut out = Vec::with_capacity(file_size as usize);

        out.extend_from_slice(b"BM");
        out.extend_from_slice(&file_size.to_le_bytes());
        out.extend_from_slice(&[0, 0, 0, 0]);
        out.extend_from_slice(&54u32.to_le_bytes());
        out.extend_from_slice(&40u32.to_le_bytes());
        out.extend_from_slice(&(width as i32).to_le_bytes());
        out.extend_from_slice(&(height as i32).to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&24u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&(row_size * height).to_le_bytes());
        out.extend_from_slice(&2835i32.to_le_bytes());
        out.extend_from_slice(&2835i32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());

        for y in (0..height).rev() {
            let start = (y * width * 4) as usize;
            let row = &self.pixels[start..start + (width * 4) as usize];
            for pixel in row.as_chunks::<4>().0 {
                out.push(pixel[2]);
                out.push(pixel[1]);
                out.push(pixel[0]);
            }
            out.resize(out.len() + (row_size - width * 3) as usize, 0);
        }

        std::fs::write(path, out)
    }

    pub fn save_png(&self, path: impl AsRef<Path>) -> Result<(), Box<dyn std::error::Error>> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }

        let file = File::create(path)?;
        let mut encoder = png::Encoder::new(BufWriter::new(file), self.width, self.height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
        let mut writer = encoder.write_header()?;
        writer.write_image_data(&self.pixels)?;
        writer.finish()?;
        Ok(())
    }
}

/// Align a row's byte length to wgpu's `COPY_BYTES_PER_ROW_ALIGNMENT`.
pub fn aligned_bytes_per_row(width: u32, bytes_per_pixel: u32) -> u32 {
    let unpadded = width * bytes_per_pixel;
    unpadded.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT
}

/// Copy a 4-byte-per-pixel texture to the CPU and return tightly packed RGBA8.
///
/// The texture must have `COPY_SRC` usage.
pub fn read_texture_rgba8(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
) -> RgbaImage {
    const BYTES_PER_PIXEL: u32 = 4;

    let size = texture.size();
    let width = size.width;
    let height = size.height;
    let bytes_per_row = aligned_bytes_per_row(width, BYTES_PER_PIXEL);

    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback buffer"),
        size: u64::from(bytes_per_row) * u64::from(height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([encoder.finish()]);

    let padded = read_buffer(device, &buffer);
    buffer.unmap();

    let mut pixels = Vec::with_capacity((width * height * BYTES_PER_PIXEL) as usize);
    for y in 0..height {
        let start = (y * bytes_per_row) as usize;
        let end = start + (width * BYTES_PER_PIXEL) as usize;
        pixels.extend_from_slice(&padded[start..end]);
    }

    RgbaImage {
        width,
        height,
        pixels,
    }
}

fn read_buffer(device: &wgpu::Device, buffer: &wgpu::Buffer) -> Vec<u8> {
    let slice = buffer.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = tx.send(result);
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("failed to wait for GPU");
    rx.recv()
        .expect("map callback was dropped")
        .expect("map failed");
    let data = slice
        .get_mapped_range()
        .expect("failed to map buffer")
        .to_vec();
    data
}
