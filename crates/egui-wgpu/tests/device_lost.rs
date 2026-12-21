//! egui-wgpu must survive a lost device, and draw the same on a new one.
//!
//! The loss is forced with [`wgpu::Device::destroy`], then a poll, which runs the same wgpu
//! code paths as a real loss after it is reported: the device is invalid, staging buffers
//! can't be made, and resources made after the loss are invalid.
//!
//! These tests need a GPU adapter. Without one, they log that and pass.

#![expect(clippy::unwrap_used)] // It's a test.

use core::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use egui::{Color32, ColorImage, TextureOptions, epaint::ClippedPrimitive};
use egui_wgpu::{RenderState, RendererOptions, ScreenDescriptor, WgpuConfiguration};

const SIZE: [u32; 2] = [256, 128];
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// A new render state on a new instance, as `egui_wgpu::winit::Painter::recover` makes it.
#[expect(clippy::print_stderr)] // Say why the test passes without testing anything.
fn new_render_state() -> Option<RenderState> {
    let config = WgpuConfiguration::default();
    let instance = pollster::block_on(config.wgpu_setup.new_instance());
    match pollster::block_on(RenderState::create(
        &config,
        &instance,
        None,
        RendererOptions::PREDICTABLE,
    )) {
        Ok(render_state) => Some(render_state),
        Err(err) => {
            eprintln!("Skipping: no wgpu device: {err}");
            None
        }
    }
}

/// Watches the device like the painter does: the loss sets `lost`, and while it is set,
/// errors are ignored. Errors while it isn't fail the test.
fn watch(device: &wgpu::Device) -> Arc<AtomicBool> {
    let lost = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&lost);
    device.set_device_lost_callback(move |_reason, _message| flag.store(true, Ordering::Release));
    let flag = Arc::clone(&lost);
    device.on_uncaptured_error(Arc::new(move |err| {
        assert!(
            flag.load(Ordering::Acquire),
            "wgpu error before the loss was reported: {err}"
        );
    }));
    lost
}

/// A small UI with text (the font atlas) and a managed texture.
struct Ui {
    ctx: egui::Context,
    texture: egui::TextureHandle,
}

impl Ui {
    fn new() -> Self {
        let ctx = egui::Context::default();
        ctx.tex_manager().write().set_retain_images(true);
        let mut image = ColorImage::filled([8, 8], Color32::DARK_BLUE);
        for i in 0..8 {
            image[(i, i)] = Color32::YELLOW;
        }
        let texture = ctx.load_texture("diagonal", image, TextureOptions::NEAREST);
        Self { ctx, texture }
    }

    /// Runs one pass showing `text`. Returns what to paint and the texture deltas.
    fn run(&self, text: &str) -> (Vec<ClippedPrimitive>, egui::TexturesDelta) {
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(SIZE[0] as f32, SIZE[1] as f32),
            )),
            time: Some(0.0),
            ..Default::default()
        };
        let output = self.ctx.run_ui(input, |ui| {
            ui.label(text);
            ui.image((self.texture.id(), egui::vec2(32.0, 32.0)));
        });
        let primitives = self.ctx.tessellate(output.shapes, output.pixels_per_point);
        (primitives, output.textures_delta)
    }
}

/// Uploads `delta` and draws `primitives` into a new texture.
///
/// Returns the pixels (empty unless `read_back`), or `None` if the upload failed.
fn paint(
    render_state: &RenderState,
    primitives: &[ClippedPrimitive],
    delta: &mut egui::TexturesDelta,
    read_back: bool,
) -> Option<Vec<u8>> {
    let device = &render_state.device;
    let queue = &render_state.queue;
    let mut renderer = render_state.renderer.write();
    #[expect(clippy::iter_over_hash_type)] // Order doesn't matter here
    for (id, image_deltas) in delta.set.drain() {
        for image_delta in image_deltas {
            renderer.update_texture(device, queue, id, &image_delta);
        }
    }

    let screen = ScreenDescriptor {
        size_in_pixels: SIZE,
        pixels_per_point: 1.0,
    };
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let user_buffers = renderer.update_buffers(device, queue, &mut encoder, primitives, &screen);

    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("target"),
        size: wgpu::Extent3d {
            width: SIZE[0],
            height: SIZE[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = target.create_view(&wgpu::TextureViewDescriptor::default());
    {
        let mut pass = encoder
            .begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("egui"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                ..Default::default()
            })
            .forget_lifetime();
        // Must not panic, even when the upload failed.
        renderer.render(&mut pass, primitives, &screen);
    }

    let bytes_per_row = SIZE[0] * 4; // A multiple of `COPY_BYTES_PER_ROW_ALIGNMENT`.
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: u64::from(bytes_per_row * SIZE[1]),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        target.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: None,
            },
        },
        target.size(),
    );
    let submission = queue.submit(core::iter::chain(user_buffers, [encoder.finish()]));
    #[expect(clippy::iter_over_hash_type)] // Order doesn't matter here
    for id in delta.free.drain() {
        renderer.free_texture(&id);
    }

    if renderer.upload_failed() {
        return None;
    }
    if !read_back {
        return Some(Vec::new());
    }

    let (sender, receiver) = std::sync::mpsc::channel();
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            sender.send(result).ok();
        });
    device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: Some(core::time::Duration::from_secs(10)),
        })
        .unwrap();
    receiver.recv().unwrap().unwrap();
    let pixels = buffer.slice(..).get_mapped_range().unwrap().to_vec();
    Some(pixels)
}

/// Runs passes until the UI is settled, and paints the last one.
fn settle_and_paint(
    ui: &Ui,
    render_state: &RenderState,
    pending: &mut egui::TexturesDelta,
) -> Vec<u8> {
    for _ in 0..3 {
        let (primitives, delta) = ui.run("Device lost?");
        pending.append(delta);
        paint(render_state, &primitives, pending, false).unwrap();
    }
    let (primitives, delta) = ui.run("Device lost?");
    pending.append(delta);
    paint(render_state, &primitives, pending, true).unwrap()
}

fn destroy(render_state: &RenderState, lost: &AtomicBool) {
    render_state.device.destroy();
    render_state
        .device
        .poll(wgpu::PollType::wait_indefinitely())
        .ok();
    assert!(
        lost.load(Ordering::Acquire),
        "The device-lost callback runs at the poll after `destroy`"
    );
}

#[test]
fn recovers_on_a_new_device_and_draws_the_same() {
    let Some(first) = new_render_state() else {
        return;
    };
    let lost = watch(&first.device);
    let ui = Ui::new();
    let mut pending = egui::TexturesDelta::default();

    let before = settle_and_paint(&ui, &first, &mut pending);
    assert!(
        before.chunks_exact(4).any(|pixel| pixel != [0, 0, 0, 255]),
        "Nothing was drawn"
    );

    destroy(&first, &lost);

    // Paint on the lost device: nothing panics, and the upload failure is reported.
    // Glyphs that are not in the atlas yet make a partial font atlas update, which is
    // uploaded to a texture on the lost device.
    let (primitives, delta) = ui.run("Lost: XYZ 0123");
    assert!(
        delta.set.contains_key(&egui::TextureId::default()),
        "The new glyphs update the font atlas"
    );
    pending.append(delta);
    assert!(paint(&first, &primitives, &mut pending, false).is_none());
    assert!(first.renderer.read().upload_failed());

    // Recover as eframe does: a new render state, a whole upload of every managed texture,
    // and the deltas that were not painted yet dropped, except their frees.
    let second = new_render_state().unwrap();
    let _lost = watch(&second.device);
    // Not `first.device != second.device`: devices of different instances can compare equal,
    // since each instance numbers its own devices.
    let reuploaded = ui.ctx.reupload_all_textures();
    assert_eq!(reuploaded, ui.ctx.tex_manager().read().num_allocated());
    pending.set.clear();

    let after = settle_and_paint(&ui, &second, &mut pending);

    // Every texture egui manages is in the new renderer:
    {
        let renderer = second.renderer.read();
        let tex_manager = ui.ctx.tex_manager();
        for (id, _) in tex_manager.read().allocated() {
            assert!(renderer.texture(id).is_some(), "{id:?} was not restored");
        }
    }

    // Control: the same UI on a third, never lost device, which gets every texture uploaded
    // from scratch.
    let third = new_render_state().unwrap();
    let _lost = watch(&third.device);
    ui.ctx.reupload_all_textures();
    pending.set.clear();
    let control = settle_and_paint(&ui, &third, &mut pending);
    assert!(
        before == control,
        "The control differs, so the comparison is not deterministic"
    );
    assert!(before == after, "The UI looks different after the recovery");
    pending.clear();
}

#[test]
fn upload_fails_without_panic_before_the_loss_is_reported() {
    let Some(render_state) = new_render_state() else {
        return;
    };
    let lost = watch(&render_state.device);
    let ui = Ui::new();
    let mut pending = egui::TexturesDelta::default();
    settle_and_paint(&ui, &render_state, &mut pending);

    // No poll: the loss is not reported yet, so any wgpu error fails the test.
    render_state.device.destroy();
    let (primitives, delta) = ui.run("Device lost?");
    assert!(delta.is_empty(), "Nothing changed, so no texture is made");
    pending.append(delta);
    assert!(paint(&render_state, &primitives, &mut pending, false).is_none());
    pending.clear();
    drop(lost);
}

#[test]
fn a_new_renderer_skips_partial_updates_of_unknown_textures() {
    let Some(render_state) = new_render_state() else {
        return;
    };
    let _lost = watch(&render_state.device);
    let mut renderer = render_state.renderer.write();
    renderer.update_texture(
        &render_state.device,
        &render_state.queue,
        egui::TextureId::Managed(7),
        &egui::epaint::ImageDelta::partial(
            [0, 0],
            ColorImage::filled([1, 1], Color32::RED),
            TextureOptions::NEAREST,
        ),
    );
    assert!(renderer.texture(&egui::TextureId::Managed(7)).is_none());
}

#[test]
fn native_texture_ids_are_not_reused_and_can_be_registered_again() {
    let Some(first) = new_render_state() else {
        return;
    };
    let _lost = watch(&first.device);
    let make_view = |device: &wgpu::Device| {
        device
            .create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&wgpu::TextureViewDescriptor::default())
    };
    let old_id = first.renderer.write().register_native_texture(
        &first.device,
        &make_view(&first.device),
        wgpu::FilterMode::Linear,
    );

    let second = new_render_state().unwrap();
    let _lost = watch(&second.device);
    let mut renderer = second.renderer.write();
    renderer.continue_user_texture_ids_after(&first.renderer.read());
    let new_id = renderer.register_native_texture(
        &second.device,
        &make_view(&second.device),
        wgpu::FilterMode::Linear,
    );
    assert_ne!(new_id, old_id, "An old id must not name a new texture");

    // The app gives its texture its old id back.
    renderer.update_egui_texture_from_wgpu_texture(
        &second.device,
        &make_view(&second.device),
        wgpu::FilterMode::Linear,
        old_id,
    );
    assert!(renderer.texture(&old_id).is_some());
}

#[test]
fn managed_textures_replay_on_a_device_with_a_smaller_texture_limit() {
    let Some(first) = new_render_state() else {
        return;
    };
    let first_lost = watch(&first.device);
    let max_side = SIZE[0];
    let original_size = [2 * max_side as usize, 128];
    assert!(first.device.limits().max_texture_dimension_2d >= original_size[0] as u32);

    let ctx = egui::Context::default();
    let manager = ctx.tex_manager();
    // This test draws its own meshes, so it does not need the empty font atlas placeholder.
    manager.write().take_delta().clear();
    manager.write().set_retain_images(true);
    let mut original = ColorImage::filled(original_size, Color32::RED);
    for row in original.pixels_mut().chunks_exact_mut(original_size[0]) {
        row[max_side as usize..].fill(Color32::GREEN);
    }
    let mut image = ctx.load_texture("oversized on recovery", original, TextureOptions::NEAREST);
    let mut control = ctx.load_texture(
        "fits the replacement device",
        ColorImage::filled([max_side as usize, 1], Color32::WHITE),
        TextureOptions::NEAREST,
    );

    let quad = |id, y| {
        let rect = egui::Rect::from_min_size(egui::pos2(0.0, y), egui::vec2(max_side as f32, 64.0));
        let mut mesh = egui::Mesh::with_texture(id);
        mesh.add_rect_with_uv(
            rect,
            egui::Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(1.0, 1.0)),
            Color32::WHITE,
        );
        ClippedPrimitive {
            clip_rect: rect,
            primitive: egui::epaint::Primitive::Mesh(mesh),
        }
    };
    let primitives = [quad(image.id(), 0.0), quad(control.id(), 64.0)];
    let draw = |state| {
        let mut delta = manager.write().take_delta();
        paint(state, &primitives, &mut delta, true).unwrap()
    };
    let texture_size = |state: &RenderState, id| {
        let renderer = state.renderer.read();
        let texture = renderer.texture(&id).unwrap().texture.as_ref().unwrap();
        [texture.width(), texture.height()]
    };
    let assert_pixel = |pixels: &[u8], x, y, color: Color32| {
        let offset = 4 * (y * SIZE[0] as usize + x);
        assert_eq!(&pixels[offset..offset + 4], &color.to_array(), "at {x},{y}");
    };
    let before = draw(&first);
    assert_eq!(
        texture_size(&first, image.id()),
        original_size.map(|n| n as u32)
    );
    assert_pixel(&before, 64, 16, Color32::RED);
    assert_pixel(&before, 192, 16, Color32::GREEN);
    assert_pixel(&before, 192, 96, Color32::WHITE);

    destroy(&first, &first_lost);
    let (device, queue) =
        pollster::block_on(first.adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits: wgpu::Limits {
                max_texture_dimension_2d: max_side,
                ..first.device.limits()
            },
            ..Default::default()
        }))
        .unwrap();
    assert_eq!(device.limits().max_texture_dimension_2d, max_side);
    let lost = watch(&device);
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let second = RenderState {
        renderer: Arc::new(egui::mutex::RwLock::new(egui_wgpu::Renderer::new(
            &device,
            FORMAT,
            RendererOptions::PREDICTABLE,
        ))),
        device,
        queue,
        ..first.clone()
    };

    // The retained image has not changed yet. Replay it before the app sends a new full image.
    assert_eq!(ctx.reupload_all_textures(), 2);
    let recovered = draw(&second);
    assert!(recovered == before, "Replay changed the rendered picture");
    assert_eq!(texture_size(&second, image.id()), [max_side, 64]);
    assert_eq!(texture_size(&second, control.id()), [max_side, 1]);
    assert_eq!(image.resolution(), original_size);

    // The patch starts beyond the GPU width, on odd coordinates in the CPU image.
    // Its projection on the GPU must update only [129..192, 2..33).
    image.set_partial(
        [257, 3],
        ColorImage::filled([126, 62], Color32::BLUE),
        TextureOptions::NEAREST,
    );
    control.set_partial(
        [128, 0],
        ColorImage::filled([128, 1], Color32::YELLOW),
        TextureOptions::NEAREST,
    );
    let patched = draw(&second);
    assert_pixel(&patched, 128, 2, Color32::GREEN);
    assert_pixel(&patched, 129, 1, Color32::GREEN);
    assert_pixel(&patched, 129, 2, Color32::BLUE);
    assert_pixel(&patched, 191, 32, Color32::BLUE);
    assert_pixel(&patched, 192, 32, Color32::GREEN);
    assert_pixel(&patched, 191, 33, Color32::GREEN);
    assert_pixel(&patched, 64, 96, Color32::WHITE);
    assert_pixel(&patched, 192, 96, Color32::YELLOW);

    // No GPU texel samples this single CPU texel. Keep it in the CPU copy for later replay.
    image.set_partial(
        [257, 3],
        ColorImage::filled([1, 1], Color32::WHITE),
        TextureOptions::NEAREST,
    );
    assert!(
        draw(&second) == patched,
        "An unsampled patch changed the picture"
    );
    {
        let manager = manager.read();
        let egui::ImageData::Color(retained) = manager.retained_image(image.id()).unwrap();
        assert_eq!(retained.resolution(), original_size);
        assert_eq!(retained[(257, 3)], Color32::WHITE);
    }
    assert_eq!(ctx.reupload_all_textures(), 2);
    assert!(
        draw(&second) == patched,
        "Replay disagrees with partial uploads"
    );

    image.set(
        ColorImage::filled([8, 8], Color32::WHITE),
        TextureOptions::NEAREST,
    );
    let replaced = draw(&second);
    assert_eq!(texture_size(&second, image.id()), [8, 8]);
    assert_pixel(&replaced, 192, 32, Color32::WHITE);
    image.set_partial(
        [4, 0],
        ColorImage::filled([4, 8], Color32::YELLOW),
        TextureOptions::NEAREST,
    );
    let exact = draw(&second);
    assert_pixel(&exact, 64, 32, Color32::WHITE);
    assert_pixel(&exact, 192, 32, Color32::YELLOW);

    let validation_error = pollster::block_on(validation.pop());
    assert!(validation_error.is_none(), "{validation_error:?}");
    assert!(!lost.load(Ordering::Acquire));
}
