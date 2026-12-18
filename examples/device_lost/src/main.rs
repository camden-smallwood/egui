//! Destroys the GPU device while the app runs, and checks that eframe recovers from it.
//!
//! After each loss, eframe must make a new device, upload egui's textures again, and paint
//! the same pixels as before, in the main window and in a second (immediate) window.
//! The app closes itself when done, and exits with a non-zero code on failure.

#![expect(rustdoc::missing_crate_level_docs)] // it's an example
#![expect(clippy::print_stdout, clippy::print_stderr)] // It reports its result.

use core::time::Duration;
use std::{sync::Arc, time::Instant};

use eframe::egui::{self, ColorImage, mutex::Mutex};

/// How many times to lose the device.
const LOSSES: u64 = 2;

/// Give up after this long.
const TIMEOUT: Duration = Duration::from_mins(1);

/// Frames to run before taking a screenshot, so the UI is settled.
const SETTLE_FRAMES: u32 = 10;

fn main() {
    env_logger::init(); // Log to stderr (if you run with `RUST_LOG=debug`).
    let options = eframe::NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        viewport: egui::ViewportBuilder::default().with_inner_size([360.0, 240.0]),
        ..Default::default()
    };
    let outcome = Arc::new(Mutex::new(None::<Result<(), String>>));
    let app_outcome = Arc::clone(&outcome);
    let result = eframe::run_native(
        "Device lost",
        options,
        Box::new(move |cc| Ok(Box::new(MyApp::new(&cc.egui_ctx, app_outcome)))),
    );

    let outcome = outcome.lock().take();
    match (result, outcome) {
        (Ok(()), Some(Ok(()))) => {
            println!("OK: recovered from {LOSSES} lost devices with the same pixels");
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
    Done,
}

struct MyApp {
    /// A managed texture, so a lost one would show.
    texture: egui::TextureHandle,

    step: Step,
    started: Instant,
    losses: u64,

    root_before: Option<Arc<ColorImage>>,
    child_before: Option<Arc<ColorImage>>,
    root_screenshot: Screenshot,
    child_screenshot: Screenshot,

    /// Set by the second window when it should take a screenshot.
    child_wants_screenshot: Arc<Mutex<bool>>,

    outcome: Arc<Mutex<Option<Result<(), String>>>>,
}

impl MyApp {
    fn new(ctx: &egui::Context, outcome: Arc<Mutex<Option<Result<(), String>>>>) -> Self {
        let mut image = ColorImage::filled([16, 16], egui::Color32::DARK_BLUE);
        for i in 0..16 {
            image[(i, i)] = egui::Color32::YELLOW;
            image[(15 - i, i)] = egui::Color32::RED;
        }
        Self {
            texture: ctx.load_texture("cross", image, egui::TextureOptions::NEAREST),
            step: Step::SettleBefore(0),
            started: Instant::now(),
            losses: 0,
            root_before: None,
            child_before: None,
            root_screenshot: Default::default(),
            child_screenshot: Default::default(),
            child_wants_screenshot: Default::default(),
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
        *self.child_wants_screenshot.lock() = true;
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
        if self.step != Step::Done && TIMEOUT < self.started.elapsed() {
            let step = self.step;
            self.finish(ctx, Err(format!("Timed out at {step:?}")));
            return;
        }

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
                log::info!("Destroying the device");
                render_state.device.destroy();
                self.losses += 1;
                self.step = Step::WaitForRecovery;
            }
            Step::WaitForRecovery => {
                if frame.wgpu_generation() == self.losses && !frame.wgpu_recovery_pending() {
                    log::info!("Recovered: generation {}", frame.wgpu_generation());
                    self.step = Step::SettleAfter(0);
                }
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
                    } else if self.losses < LOSSES {
                        self.step = Step::Destroy;
                    } else {
                        self.finish(ctx, Ok(()));
                    }
                }
            }
            Step::Done => {}
        }
    }
}

impl eframe::App for MyApp {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.advance(&ctx, frame);

        egui::CentralPanel::default().show(ui, |ui| {
            ui.heading("Device lost");
            ui.label("The GPU device is destroyed twice. The pixels must stay the same.");
            ui.image((self.texture.id(), egui::vec2(64.0, 64.0)));
        });

        let child_wants_screenshot = Arc::clone(&self.child_wants_screenshot);
        let child_screenshot = Arc::clone(&self.child_screenshot);
        let texture = self.texture.id();
        ctx.show_viewport_immediate(
            egui::ViewportId::from_hash_of("second window"),
            egui::ViewportBuilder::default()
                .with_title("Second window")
                .with_inner_size([200.0, 140.0]),
            move |ui, _class| {
                egui::CentralPanel::default().show(ui, |ui| {
                    ui.label("A second window");
                    ui.image((texture, egui::vec2(32.0, 32.0)));
                });
                if core::mem::take(&mut *child_wants_screenshot.lock()) {
                    let screenshot = Arc::clone(&child_screenshot);
                    ui.ctx()
                        .request_screenshot(move |image| *screenshot.lock() = Some(image));
                }
            },
        );

        if self.step != Step::Done {
            ctx.request_repaint();
        }
    }
}
