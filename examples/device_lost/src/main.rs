//! Destroys the GPU device while the app runs, and checks that eframe recovers from it.
//!
//! The first loss recovers immediately. For the second loss, the native adapter selector
//! rejects several attempts before permitting a replacement. The second loss is reported
//! from a worker while the app is idle. Both windows must then paint the same pixels as
//! before, including their managed textures. Run with `--deferred` to give the second
//! window its own redraws. With `--hidden-root` the immediate window stays visible
//! while the root hides, changes one texture and drops another after the child
//! has drawn, then loses its device a second time.
//! The app closes itself when done, and exits with a non-zero code on failure.

#![expect(rustdoc::missing_crate_level_docs)] // it's an example
#![expect(clippy::print_stdout, clippy::print_stderr)] // It reports its result.

use core::time::Duration;
use std::sync::{Arc, mpsc};
use std::time::Instant;

use eframe::egui::{self, ColorImage, mutex::Mutex};
use eframe::egui_wgpu::{
    Callback, CallbackResources, CallbackTrait, ScreenDescriptor, WgpuSetupCreateNew,
};
use eframe::wgpu;

/// How many times to lose the device.
const LOSSES: u64 = 2;

/// Delay after each rejected selection, including two attempts at the cap.
const RETRY_DELAYS: [Duration; 6] = [
    Duration::from_millis(250),
    Duration::from_millis(500),
    Duration::from_secs(1),
    Duration::from_secs(2),
    Duration::from_secs(5),
    Duration::from_secs(5),
];

/// Give up after this long.
const TIMEOUT: Duration = Duration::from_mins(1);

/// Frames to run before taking a screenshot, so the UI is settled.
const SETTLE_FRAMES: u32 = 10;

#[derive(Default)]
struct RetryProbe {
    remaining_rejections: usize,
    rejected_at: Vec<Instant>,
    accepted_at: Option<Instant>,
    initial_adapter: Option<eframe::wgpu::AdapterInfo>,
}

impl RetryProbe {
    fn verify(&self) -> Result<(), String> {
        let Some(accepted_at) = self.accepted_at else {
            return Err("The selector never accepted a replacement after rejecting one".to_owned());
        };
        if self.rejected_at.len() != RETRY_DELAYS.len() {
            return Err(format!(
                "Expected {} rejected selections, saw {}",
                RETRY_DELAYS.len(),
                self.rejected_at.len()
            ));
        }
        let next_attempts = self
            .rejected_at
            .iter()
            .copied()
            .skip(1)
            .chain([accepted_at]);
        for ((rejected, next), delay) in
            self.rejected_at.iter().zip(next_attempts).zip(RETRY_DELAYS)
        {
            let elapsed = next.duration_since(*rejected);
            if elapsed < delay {
                return Err(format!(
                    "Retried after {elapsed:?}, before the {delay:?} deadline"
                ));
            }
        }
        Ok(())
    }
}

fn main() {
    env_logger::init(); // Log to stderr (if you run with `RUST_LOG=debug`).
    let deferred = std::env::args_os().any(|arg| arg == "--deferred");
    let hidden_root = std::env::args_os().any(|arg| arg == "--hidden-root");
    assert!(
        !(deferred && hidden_root),
        "The hidden-root check needs an immediate child"
    );
    let retry = Arc::new(Mutex::new(RetryProbe::default()));
    let selector_probe = Arc::clone(&retry);
    let setup = WgpuSetupCreateNew {
        native_adapter_selector: Some(Arc::new(move |adapters, surface| {
            let mut probe = selector_probe.lock();
            if probe.remaining_rejections > 0 {
                probe.remaining_rejections -= 1;
                probe.rejected_at.push(Instant::now());
                return Err("device_lost example temporarily refuses adapter selection".to_owned());
            }
            let adapter = adapters
                .iter()
                .find(|adapter| {
                    surface.is_none_or(|surface| adapter.is_surface_supported(surface))
                        && probe
                            .initial_adapter
                            .as_ref()
                            .is_none_or(|info| info == &adapter.get_info())
                })
                .cloned()
                .ok_or_else(|| "The example's compatible adapter is unavailable".to_owned())?;
            // Keep the pixel oracle on one adapter even on machines that have several.
            probe
                .initial_adapter
                .get_or_insert_with(|| adapter.get_info());
            if !probe.rejected_at.is_empty() {
                probe.accepted_at.get_or_insert_with(Instant::now);
            }
            Ok(adapter)
        })),
        ..WgpuSetupCreateNew::without_display_handle()
    };
    let options = eframe::NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        viewport: egui::ViewportBuilder::default().with_inner_size([360.0, 240.0]),
        wgpu_options: eframe::WgpuConfiguration {
            wgpu_setup: setup.into(),
            ..Default::default()
        },
        ..Default::default()
    };
    let outcome = Arc::new(Mutex::new(None::<Result<(), String>>));
    let app_outcome = Arc::clone(&outcome);
    let (finished, watchdog) = mpsc::channel::<()>();
    let result = eframe::run_native(
        "Device lost",
        options,
        Box::new(move |cc| {
            if cc.egui_ctx.embed_viewports() {
                return Err("This example needs separate native viewports".into());
            }
            let app = MyApp::new(&cc.egui_ctx, app_outcome, retry, deferred, hidden_root);
            let ctx = cc.egui_ctx.clone();
            // Rescue a stalled example just once, so periodic UI repaints cannot mask
            // a missing wake-up in the real retry path.
            std::thread::Builder::new()
                .name("recovery watchdog".into())
                .spawn(move || {
                    if matches!(
                        watchdog.recv_timeout(TIMEOUT),
                        Err(mpsc::RecvTimeoutError::Timeout)
                    ) {
                        ctx.request_repaint();
                    }
                })?;
            Ok(Box::new(app))
        }),
    );
    let _ = finished.send(());

    let outcome = outcome.lock().take();
    match (result, outcome) {
        (Ok(()), Some(Ok(()))) => {
            println!(
                "OK: recovered from {LOSSES} lost devices with the same pixels in both windows, after {} rejected selections",
                RETRY_DELAYS.len()
            );
        }
        (Err(err), _) => {
            eprintln!("FAILED: eframe ended with an error: {err}");
            std::process::exit(1);
        }
        (Ok(()), Some(Err(err))) => {
            eprintln!("FAILED: {err}");
            std::process::exit(1);
        }
        (Ok(()), None) => {
            eprintln!("FAILED: the app was closed before it was done");
            std::process::exit(1);
        }
    }
}

type Screenshot = Arc<Mutex<Option<Arc<ColorImage>>>>;

fn child_id() -> egui::ViewportId {
    egui::ViewportId::from_hash_of("second window")
}

/// The child must never paint on a renderer that root `App::logic` has not initialized.
struct RootResourcesInstalled;

impl CallbackTrait for RootResourcesInstalled {
    fn prepare(
        &self,
        _device: &wgpu::Device,
        _queue: &wgpu::Queue,
        _screen: &ScreenDescriptor,
        _encoder: &mut wgpu::CommandEncoder,
        resources: &mut CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        assert!(
            resources.get::<Self>().is_some(),
            "the child painted before root logic installed the renderer's resources"
        );
        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        _pass: &mut wgpu::RenderPass<'static>,
        _resources: &CallbackResources,
    ) {
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Step {
    /// Let the UI settle, then take the screenshots to compare with.
    SettleBefore(u32),
    WaitForScreenshotsBefore,

    /// Lose the device.
    Destroy,
    WaitForRecovery,

    /// Let the UI settle on the new device, then take screenshots.
    SettleAfter(u32),
    WaitForScreenshotsAfter,
    WaitForHiddenRoot,
    CaptureBeforeHiddenChange,
    DropAfterChild,
    CheckChildFree(egui::TextureId),
    WaitForHiddenSamples,
    Done,
}

struct MyApp {
    /// A managed texture, so a lost one would show.
    texture: egui::TextureHandle,
    /// Dropped after the last immediate callback of a hidden root pass.
    orphan: Option<egui::TextureHandle>,
    /// The hidden root patches the left texel; the right texel is a control.
    hidden_probe: Option<egui::TextureHandle>,
    hidden_samples: [Screenshot; 2],
    hidden_root: bool,

    step: Step,
    started: Instant,
    losses: u64,
    retry: Arc<Mutex<RetryProbe>>,
    saw_pending_retry: bool,
    deferred: bool,

    root_before: Option<Arc<ColorImage>>,
    child_before: Option<Arc<ColorImage>>,
    root_screenshot: Screenshot,
    child_screenshot: Screenshot,

    outcome: Arc<Mutex<Option<Result<(), String>>>>,
}

impl MyApp {
    fn new(
        ctx: &egui::Context,
        outcome: Arc<Mutex<Option<Result<(), String>>>>,
        retry: Arc<Mutex<RetryProbe>>,
        deferred: bool,
        hidden_root: bool,
    ) -> Self {
        let mut image = ColorImage::filled([16, 16], egui::Color32::DARK_BLUE);
        for i in 0..16 {
            image[(i, i)] = egui::Color32::YELLOW;
            image[(15 - i, i)] = egui::Color32::RED;
        }
        Self {
            texture: ctx.load_texture("cross", image, egui::TextureOptions::NEAREST),
            orphan: hidden_root.then(|| {
                ctx.load_texture(
                    "orphan",
                    ColorImage::filled([8, 8], egui::Color32::RED),
                    egui::TextureOptions::NEAREST,
                )
            }),
            hidden_probe: hidden_root.then(|| {
                ctx.load_texture(
                    "hidden root upload",
                    ColorImage::new([2, 1], vec![egui::Color32::MAGENTA, egui::Color32::CYAN]),
                    egui::TextureOptions::NEAREST,
                )
            }),
            hidden_samples: Default::default(),
            hidden_root,
            step: Step::SettleBefore(0),
            started: Instant::now(),
            losses: 0,
            retry,
            saw_pending_retry: false,
            deferred,
            root_before: None,
            child_before: None,
            root_screenshot: Default::default(),
            child_screenshot: Default::default(),
            outcome,
        }
    }

    fn finish(&mut self, ctx: &egui::Context, outcome: Result<(), String>) {
        if let Err(err) = &outcome {
            log::error!("{err}");
        }
        *self.outcome.lock() = Some(outcome);
        self.step = Step::Done;
        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
    }

    fn request_screenshots(&self, ctx: &egui::Context) {
        let screenshot = Arc::clone(&self.root_screenshot);
        ctx.request_screenshot(move |image| *screenshot.lock() = Some(image));
        Self::request_child_screenshot(ctx, &self.child_screenshot);
    }

    fn request_child_screenshot(ctx: &egui::Context, screenshot: &Screenshot) {
        let screenshot = Arc::clone(screenshot);
        ctx.send_viewport_cmd_to(
            child_id(),
            egui::ViewportCommand::Screenshot(egui::ScreenshotCallback::new(move |image| {
                *screenshot.lock() = Some(image);
            })),
        );
    }

    fn check_hidden_samples(before: &ColorImage, next: &ColorImage) -> Result<(), String> {
        use egui::Color32;

        if before.resolution() != next.resolution() {
            return Err("The hidden-root child screenshot changed size".to_owned());
        }
        let mut changed = 0;
        let mut unchanged = 0;
        for (&before, &next) in before.pixels().iter().zip(next.pixels()) {
            if before == Color32::MAGENTA {
                changed += 1;
                if next != Color32::GREEN {
                    return Err(format!(
                        "The next child frame sampled {next:?}, expected green"
                    ));
                }
            }
            if before == Color32::CYAN {
                unchanged += 1;
                if next != Color32::CYAN {
                    return Err("The partial upload changed the untouched texel".to_owned());
                }
            }
        }
        if changed == 0 || unchanged == 0 {
            return Err("The pre-update child frame did not show both probe texels".to_owned());
        }
        Ok(())
    }

    /// Both screenshots, once both arrived.
    fn take_screenshots(&self) -> Option<(Arc<ColorImage>, Arc<ColorImage>)> {
        let mut root = self.root_screenshot.lock();
        let mut child = self.child_screenshot.lock();
        if root.is_some() && child.is_some() {
            Some((root.take()?, child.take()?))
        } else {
            None
        }
    }

    fn advance(&mut self, ctx: &egui::Context, frame: &eframe::Frame) {
        match self.step {
            Step::SettleBefore(frames) => {
                if frames < SETTLE_FRAMES {
                    self.step = Step::SettleBefore(frames + 1);
                } else {
                    self.request_screenshots(ctx);
                    self.step = Step::WaitForScreenshotsBefore;
                }
            }
            Step::WaitForScreenshotsBefore => {
                if let Some((root, child)) = self.take_screenshots() {
                    if [&root, &child]
                        .iter()
                        .any(|image| !image.pixels().windows(2).any(|pair| pair[0] != pair[1]))
                    {
                        self.finish(
                            ctx,
                            Err("One of the baseline screenshots is blank".to_owned()),
                        );
                        return;
                    }
                    self.root_before = Some(root);
                    self.child_before = Some(child);
                    self.step = Step::Destroy;
                }
            }
            Step::Destroy => {
                let Some(render_state) = frame.wgpu_render_state() else {
                    self.finish(ctx, Err("No wgpu render state".to_owned()));
                    return;
                };
                if self.losses + 1 == LOSSES {
                    if self.hidden_root && ctx.input(|i| i.viewport().visible()) != Some(false) {
                        self.finish(
                            ctx,
                            Err("Root became visible before the idle loss".to_owned()),
                        );
                        return;
                    }
                    self.retry.lock().remaining_rejections = RETRY_DELAYS.len();
                    let device = render_state.device.clone();
                    if let Err(err) = std::thread::Builder::new()
                        .name("idle device loss".into())
                        .spawn(move || {
                            // Let already queued redraws drain. The device-loss callback
                            // must wake the idle event loop without a UI repaint request.
                            std::thread::sleep(Duration::from_millis(500));
                            log::info!("Destroying the idle device");
                            device.destroy();
                            let _ = device.poll(wgpu::PollType::Poll);
                        })
                    {
                        self.finish(ctx, Err(format!("Could not start the loss worker: {err}")));
                        return;
                    }
                } else {
                    log::info!("Destroying the device");
                    render_state.device.destroy();
                }
                self.losses += 1;
                self.step = Step::WaitForRecovery;
            }
            Step::SettleAfter(frames) => {
                if frames < SETTLE_FRAMES {
                    self.step = Step::SettleAfter(frames + 1);
                } else {
                    self.request_screenshots(ctx);
                    self.step = Step::WaitForScreenshotsAfter;
                }
            }
            Step::WaitForScreenshotsAfter => {
                if let Some((root, child)) = self.take_screenshots() {
                    if self.root_before.as_ref() != Some(&root) {
                        self.finish(ctx, Err("The main window looks different".to_owned()));
                    } else if self.child_before.as_ref() != Some(&child) {
                        self.finish(ctx, Err("The second window looks different".to_owned()));
                    } else if self.losses < LOSSES && self.hidden_root {
                        ctx.send_viewport_cmd(egui::ViewportCommand::Visible(false));
                        self.step = Step::WaitForHiddenRoot;
                    } else if self.losses < LOSSES {
                        self.step = Step::Destroy;
                    } else {
                        self.finish(ctx, Ok(()));
                    }
                }
            }
            Step::WaitForHiddenRoot => {
                if ctx.input(|i| i.viewport().visible()) == Some(false) {
                    self.step = Step::CaptureBeforeHiddenChange;
                }
            }
            Step::CheckChildFree(id) => {
                if ctx.input(|i| i.viewport().visible()) != Some(false) {
                    self.finish(
                        ctx,
                        Err("Root became visible during the upload check".to_owned()),
                    );
                } else if frame
                    .wgpu_render_state()
                    .is_none_or(|state| state.renderer.read().texture(&id).is_none())
                {
                    self.finish(
                        ctx,
                        Err("The root already painted the orphan's free".to_owned()),
                    );
                }
            }
            Step::WaitForHiddenSamples => {
                let [before, next] = &self.hidden_samples;
                let samples = before.lock().clone().zip(next.lock().clone());
                if let Some((before, next)) = samples {
                    if let Err(err) = Self::check_hidden_samples(&before, &next) {
                        self.finish(ctx, Err(err));
                        return;
                    }
                    // Negative control: the same oracle must reject a frame that
                    // still contains the pre-update pixels.
                    if Self::check_hidden_samples(&before, &before).is_ok() {
                        self.finish(
                            ctx,
                            Err("The upload check accepted stale pixels".to_owned()),
                        );
                        return;
                    }
                    // Restore the original probe for the existing byte-exact
                    // recovery comparison after the second loss.
                    let Some(probe) = &mut self.hidden_probe else {
                        self.finish(ctx, Err("The hidden-root probe is missing".to_owned()));
                        return;
                    };
                    probe.set_partial(
                        [0, 0],
                        ColorImage::filled([1, 1], egui::Color32::MAGENTA),
                        egui::TextureOptions::NEAREST,
                    );
                    log::info!(
                        "The next child-only frame sampled the hidden root's partial upload"
                    );
                    self.step = Step::Destroy;
                }
            }
            Step::WaitForRecovery
            | Step::CaptureBeforeHiddenChange
            | Step::DropAfterChild
            | Step::Done => {}
        }
    }
}

impl eframe::App for MyApp {
    fn logic(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        if let Some(render_state) = frame.wgpu_render_state() {
            render_state
                .renderer
                .write()
                .callback_resources
                .insert(RootResourcesInstalled);
        }
        if self.step != Step::Done && TIMEOUT <= self.started.elapsed() {
            let step = self.step;
            self.finish(ctx, Err(format!("Timed out at {step:?}")));
            return;
        }
        if self.step != Step::WaitForRecovery {
            return;
        }

        // An occluded root may get a logic-only redraw. Observe the replacement
        // here so the screenshot sequence can resume even if its UI was skipped.
        let generation = frame.wgpu_generation();
        if frame.wgpu_recovery_pending() {
            if generation != self.losses - 1 || frame.wgpu_render_state().is_some() {
                self.finish(
                    ctx,
                    Err(
                        "A pending recovery published a render state or advanced the generation"
                            .to_owned(),
                    ),
                );
            } else if self.losses == LOSSES {
                self.saw_pending_retry = true;
            }
            return;
        }
        if generation != self.losses {
            if generation != self.losses - 1 {
                self.finish(
                    ctx,
                    Err(format!("Unexpected render generation {generation}")),
                );
            }
            return;
        }
        if frame.wgpu_render_state().is_none() {
            self.finish(
                ctx,
                Err("Recovery advanced the generation without a render state".to_owned()),
            );
            return;
        }
        if self.losses == LOSSES {
            let retries = self.retry.lock().verify();
            if let Err(err) = retries {
                self.finish(ctx, Err(err));
                return;
            }
            if !self.saw_pending_retry {
                self.finish(
                    ctx,
                    Err("App logic never ran during failed recovery".to_owned()),
                );
                return;
            }
            if self.hidden_root {
                ctx.send_viewport_cmd(egui::ViewportCommand::Visible(true));
            }
        }
        log::info!("Recovered: generation {generation}");
        self.step = Step::SettleAfter(0);
        ctx.send_viewport_cmd(egui::ViewportCommand::RequestPaintWhileHidden);
    }

    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.advance(&ctx, frame);

        egui::CentralPanel::default().show(ui, |ui| {
            ui.heading("Device lost");
            ui.label("The GPU device is destroyed twice. The pixels must stay the same.");
            ui.image((self.texture.id(), egui::vec2(64.0, 64.0)));
        });

        let texture = self.texture.id();
        let probe = self.hidden_probe.as_ref().map(egui::TextureHandle::id);
        let builder = egui::ViewportBuilder::default()
            .with_title("Second window")
            .with_inner_size([200.0, 140.0]);
        let child_ui = move |ui: &mut egui::Ui, _class| {
            egui::CentralPanel::default().show(ui, |ui| {
                ui.label("A second window");
                let image = ui.image((texture, egui::vec2(32.0, 32.0)));
                ui.painter().add(Callback::new_paint_callback(
                    image.rect,
                    RootResourcesInstalled,
                ));
                if let Some(probe) = probe {
                    ui.image((probe, egui::vec2(64.0, 32.0)));
                }
            });
        };
        if self.deferred {
            ctx.show_viewport_deferred(child_id(), builder, child_ui);
        } else {
            ctx.show_viewport_immediate(child_id(), builder, child_ui);
            match self.step {
                Step::CaptureBeforeHiddenChange => {
                    Self::request_child_screenshot(&ctx, &self.hidden_samples[0]);
                    self.step = Step::DropAfterChild;
                }
                Step::DropAfterChild => {
                    if let (Some(orphan), Some(probe)) =
                        (self.orphan.take(), &mut self.hidden_probe)
                    {
                        probe.set_partial(
                            [0, 0],
                            ColorImage::filled([1, 1], egui::Color32::GREEN),
                            egui::TextureOptions::NEAREST,
                        );
                        // This command is queued after the old child frame has
                        // submitted. It captures the next child draw, with no
                        // root paint or intervening probe upload.
                        Self::request_child_screenshot(&ctx, &self.hidden_samples[1]);
                        self.step = Step::CheckChildFree(orphan.id());
                    } else {
                        self.finish(
                            &ctx,
                            Err("A hidden-root test texture is missing".to_owned()),
                        );
                    }
                }
                Step::CheckChildFree(id) => {
                    let freed = frame.wgpu_render_state().is_some_and(|state| {
                        let renderer = state.renderer.read();
                        renderer.texture(&id).is_none() && renderer.texture(&texture).is_some()
                    });
                    if freed {
                        log::info!(
                            "The surviving immediate window freed the hidden root's texture"
                        );
                        self.step = Step::WaitForHiddenSamples;
                    } else {
                        self.finish(
                            &ctx,
                            Err("The surviving child failed to free only the orphan".to_owned()),
                        );
                    }
                }
                _ => {}
            }
        }

        if !matches!(self.step, Step::WaitForRecovery | Step::Done) {
            let check_hidden_root =
                matches!(
                    self.step,
                    Step::WaitForHiddenRoot
                        | Step::CaptureBeforeHiddenChange
                        | Step::DropAfterChild
                        | Step::CheckChildFree(_)
                        | Step::WaitForHiddenSamples
                ) || (self.hidden_root && self.losses == 1 && self.step == Step::Destroy);
            if check_hidden_root {
                ctx.request_repaint();
                ctx.request_repaint_of(child_id());
            } else {
                // An ordinary redraw may skip UI when another window covers the root.
                ctx.send_viewport_cmd(egui::ViewportCommand::RequestPaintWhileHidden);
                if self.deferred {
                    // A deferred viewport paints independently. It must also
                    // submit frames while its screenshot readback is pending.
                    ctx.send_viewport_cmd_to(
                        child_id(),
                        egui::ViewportCommand::RequestPaintWhileHidden,
                    );
                }
            }
        }
    }
}
