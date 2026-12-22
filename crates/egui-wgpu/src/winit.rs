#![expect(clippy::missing_errors_doc)]
#![expect(unsafe_code)]

use crate::{RenderState, SurfaceConfig, SurfaceErrorAction, WgpuConfiguration, renderer};
use crate::{RendererOptions, capture::CaptureState};
use core::num::NonZeroU32;
use core::sync::atomic::{AtomicU64, Ordering};
use core::time::Duration;
use egui::{Context, ViewportId, ViewportIdMap, ViewportIdSet};
use std::sync::Arc;
use web_time::Instant;

cfg_select! {
    all(target_os = "windows", feature = "windows-present-above-child-windows") => {
        mod topmost_visual;
        use topmost_visual::TopmostVisual;
    }
    _ => {
        /// Only exists on Windows, with the `windows-present-above-child-windows` feature.
        type TopmostVisual = core::convert::Infallible;
    }
}

struct SurfaceState {
    surface: wgpu::Surface<'static>,

    /// The visual that [`Self::surface`] presents into, with
    /// `WgpuConfiguration::present_above_child_windows`.
    ///
    /// Declared after [`Self::surface`], so that it is dropped after it.
    topmost_visual: Option<TopmostVisual>,

    transparent: bool,
    width: u32,
    height: u32,
    resizing: bool,

    /// See [`Painter::set_present_with_transaction`].
    present_with_transaction: bool,

    configuration: SurfaceConfigurationStatus,
    needs_reconfigure: bool,
    recreation: SurfaceRecreation,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SurfaceConfigurationStatus {
    Unconfigured,
    Incompatible,
    #[cfg(not(target_arch = "wasm32"))]
    ValidationFailed,
    Configured,
}

/// Native wgpu reports validation from `Surface::configure` through the device's error sink.
#[cfg(not(target_arch = "wasm32"))]
fn validate_surface_configuration(
    device: &wgpu::Device,
    configure: impl FnOnce(),
) -> SurfaceConfigurationStatus {
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    configure();

    // wgpu-core pops immediately and returns a ready future. Never wait for GPU work here.
    let mut result = core::pin::pin!(scope.pop());
    let mut context = core::task::Context::from_waker(core::task::Waker::noop());
    match result.as_mut().poll(&mut context) {
        core::task::Poll::Ready(None) => SurfaceConfigurationStatus::Configured,
        core::task::Poll::Ready(Some(err)) => {
            log::debug!("Couldn't configure the wgpu surface: {err}");
            SurfaceConfigurationStatus::ValidationFailed
        }
        core::task::Poll::Pending => {
            log::warn!("wgpu surface configuration validation did not complete synchronously");
            SurfaceConfigurationStatus::ValidationFailed
        }
    }
}

#[derive(Default)]
struct SurfaceRecreation {
    needed: bool,
    retry: Option<Retry>,
}

impl SurfaceRecreation {
    fn is_due(&self, now: Instant) -> bool {
        self.needed
            && self
                .retry
                .as_ref()
                .is_none_or(|retry| now >= retry.next_try_at)
    }

    fn defer(&mut self, now: Instant) -> Instant {
        let failed_attempts = self
            .retry
            .as_ref()
            .map_or(1, |retry| retry.failed_attempts.saturating_add(1));
        let next_try_at = now + recovery_backoff(failed_attempts);
        self.needed = true;
        self.retry = Some(Retry {
            failed_attempts,
            next_try_at,
        });
        next_try_at
    }
}

/// A removed adapter can fail acquisitions before we hear from its loss callback.
/// Count consecutive failures per viewport on the current device, even if a
/// status handler asks us to replace the surface between acquisitions.
#[derive(Default)]
struct Acquisition {
    validation_failures: ViewportIdMap<u8>,
}

impl Acquisition {
    /// Returns `None` when a device we own should be replaced.
    fn surface_error_action(
        &mut self,
        viewport_id: ViewportId,
        status: &wgpu::CurrentSurfaceTexture,
        config: &WgpuConfiguration,
    ) -> Option<SurfaceErrorAction> {
        if matches!(config.wgpu_setup, crate::WgpuSetup::CreateNew(_)) {
            if matches!(status, wgpu::CurrentSurfaceTexture::Validation) {
                const MAX_VALIDATION_FAILURES: u8 = 3;
                let failures = self.validation_failures.entry(viewport_id).or_default();
                *failures = failures.saturating_add(1);
                if *failures >= MAX_VALIDATION_FAILURES {
                    return None;
                }
            } else {
                self.reset(viewport_id);
            }
        }
        Some((config.on_surface_status)(status))
    }

    fn reset(&mut self, viewport_id: ViewportId) {
        self.validation_failures.remove(&viewport_id);
    }
}

impl SurfaceState {
    const REQUIRED_USAGE: wgpu::TextureUsages = wgpu::TextureUsages::RENDER_ATTACHMENT;

    fn is_configured(&self) -> bool {
        self.configuration == SurfaceConfigurationStatus::Configured
    }

    fn supports_render_target(
        capabilities: &wgpu::SurfaceCapabilities,
        format: wgpu::TextureFormat,
    ) -> bool {
        capabilities.formats.contains(&format)
            && capabilities.usages.contains(Self::REQUIRED_USAGE)
            && !capabilities.present_modes.is_empty()
    }

    /// Makes a Metal surface present in the current Core Animation transaction, or not.
    ///
    /// Does nothing for other surfaces.
    fn update_present_with_transaction(&self) {
        cfg_select! {
            all(target_os = "macos", feature = "macos-window-resize-jitter-fix") => {
                // Resizing is a bit tricky on macOS.
                // It requires enabling ["present_with_transaction"](https://developer.apple.com/documentation/quartzcore/cametallayer/presentswithtransaction)
                // flag to avoid jittering during the resize. Even though resize jittering on macOS
                // is common across rendering backends, the solution for wgpu/metal is known.
                //
                // See https://github.com/emilk/egui/issues/903
                // SAFETY: `as_hal::<Metal>()` returns `None` unless this surface is backed by
                // wgpu's Metal backend.
                if let Some(hal_surface) = unsafe { self.surface.as_hal::<wgpu::hal::api::Metal>() }
                {
                    hal_surface
                        .render_layer()
                        .lock()
                        .setPresentsWithTransaction(self.resizing || self.present_with_transaction);
                }
            }
            _ => {
                _ = self;
            }
        }
    }

    /// Shows the swap chain of a surface that presents above the child windows, once
    /// configuring the surface has created it.
    ///
    /// Does nothing for other surfaces.
    fn commit_topmost_visual(&self) {
        cfg_select! {
            all(target_os = "windows", feature = "windows-present-above-child-windows") => {
                if let Some(topmost_visual) = &self.topmost_visual
                    && let Err(err) = topmost_visual.commit()
                {
                    log::error!("Failed to show egui above the child windows of its window: {err}");
                }
            }
            _ => {
                _ = self;
            }
        }
    }
}

/// Waits for screenshot readbacks on its own thread, so painting never blocks on the GPU.
///
/// wgpu only runs a readback callback when something polls the device.
/// Without this thread, that only happens on the next frame's submit.
/// A hidden window may never paint that frame, so its screenshot would never arrive.
///
/// Not on wasm: there is no thread there, and the browser runs the callbacks by itself.
#[cfg(not(target_arch = "wasm32"))]
struct ReadbackWaiter {
    submissions: std::sync::mpsc::Sender<wgpu::SubmissionIndex>,
}

#[cfg(not(target_arch = "wasm32"))]
impl ReadbackWaiter {
    fn new(device: wgpu::Device) -> std::io::Result<Self> {
        let (submissions, rx) = std::sync::mpsc::channel::<wgpu::SubmissionIndex>();
        std::thread::Builder::new()
            .name("egui_wgpu_readback".to_owned())
            .spawn(move || {
                // The thread ends when the painter, and with it the sender, is dropped.
                while let Ok(submission) = rx.recv() {
                    wait_for_readback(&device, submission);
                }
            })?;
        Ok(Self { submissions })
    }
}

/// Blocks until the GPU is done with `submission`, and runs its readback callbacks.
#[cfg(not(target_arch = "wasm32"))]
fn wait_for_readback(device: &wgpu::Device, submission: wgpu::SubmissionIndex) {
    profiling::function_scope!();
    if let Err(err) = device.poll(wgpu::PollType::Wait {
        submission_index: Some(submission),
        timeout: None,
    }) {
        log::warn!("Failed to wait for the screenshot readback: {err}");
    }
}

/// The device-loss state of a [`Painter`], shared with the callbacks it installs on each
/// device it makes.
#[derive(Default)]
struct LossState {
    /// The device serial and the loss/shutdown flags must change atomically: a callback
    /// can run concurrently with the painter replacing the device.
    status: AtomicU64,
}

impl LossState {
    const LOST: u64 = 1;
    const SHUTTING_DOWN: u64 = 2;
    const SERIAL_STEP: u64 = 4;

    fn device_serial(&self) -> u64 {
        self.status.load(Ordering::Acquire) & !(Self::SERIAL_STEP - 1)
    }

    fn lost(&self) -> bool {
        self.status.load(Ordering::Acquire) & Self::LOST != 0
    }

    fn replace_device(&self) {
        let status = self.status.load(Ordering::Acquire) & !Self::LOST;
        self.status
            .store(status.wrapping_add(Self::SERIAL_STEP), Ordering::Release);
    }

    fn mark_lost(&self, serial: u64) -> bool {
        self.status
            .compare_exchange(
                serial,
                serial | Self::LOST,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
    }

    fn shut_down(&self) {
        self.status.fetch_or(Self::SHUTTING_DOWN, Ordering::AcqRel);
    }
}

/// Watches a device the painter made, so its loss sets the flag and wakes the event loop.
///
/// Also installs an uncaptured-error handler. While the device is lost it logs and ignores
/// errors: wgpu reports some as validation errors, e.g. a write to a buffer made after the
/// loss. Otherwise it does what wgpu's default handler does, which is to panic.
fn watch_device(
    loss: &Arc<LossState>,
    device: &wgpu::Device,
    wake: Option<Arc<dyn Fn() + Send + Sync>>,
) {
    let device_serial = loss.device_serial();

    let state = Arc::clone(loss);
    device.set_device_lost_callback(move |reason, message| {
        // Do not enter egui here: wgpu may call us while it or egui holds a lock.
        if state.mark_lost(device_serial) {
            if let Some(wake) = &wake {
                wake();
            }
            log::warn!("wgpu device lost ({reason:?}): {message}");
        } else {
            log::debug!("A retired wgpu device was lost ({reason:?}): {message}");
        }
    });

    let state = Arc::clone(loss);
    device.on_uncaptured_error(Arc::new(move |err| {
        if state.status.load(Ordering::Acquire) != device_serial {
            log::debug!("Ignoring a wgpu error on a lost device: {err}");
            return;
        }
        // Same as wgpu's default handler.
        log::error!("Handling wgpu errors as fatal by default");
        panic!("wgpu error: {err}\n");
    }));
}

/// How long device and surface recovery wait after `failed_attempts` failures.
///
/// It never gives up: a GPU can take a while to come back, e.g. after the computer wakes.
fn recovery_backoff(failed_attempts: u32) -> Duration {
    match failed_attempts {
        0 => Duration::ZERO,
        1 => Duration::from_millis(250),
        2 => Duration::from_millis(500),
        3 => Duration::from_secs(1),
        4 => Duration::from_secs(2),
        _ => Duration::from_secs(5),
    }
}

struct Retry {
    /// How many attempts failed.
    failed_attempts: u32,

    /// When to try again.
    next_try_at: Instant,
}

/// What [`Painter::recover`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecoverOutcome {
    /// The device is fine. Nothing was done.
    NotNeeded,

    /// The lost device was replaced by a new one.
    ///
    /// [`Painter::render_state`] now returns the new [`RenderState`], and
    /// [`Painter::generation`] went up by one. The managed textures are uploaded again
    /// from the next pass on: see [`egui::Context::reupload_all_textures`].
    /// Texture deltas that were not painted yet can be dropped, except their frees.
    Recovered,

    /// The device is lost, and there is no new one yet.
    ///
    /// Nothing is painted until there is. A later call tries again, after a delay that grows
    /// up to five seconds. A repaint is requested for then.
    NotYet,
}

/// Everything you need to paint egui with [`wgpu`] on [`winit`].
///
/// Alternatively you can use [`crate::Renderer`] directly.
///
/// NOTE: all egui viewports share the same painter.
///
/// # Device loss
///
/// The GPU device can be lost, e.g. after the computer sleeps, when the driver resets or
/// updates, or when a GPU is removed. Then:
///
/// * Painting does nothing until a new device replaces the lost one. Nothing panics.
/// * Call [`Self::recover`] once per frame, before running the UI. It makes a new
///   [`wgpu::Instance`], adapter, device, [`RenderState`] and [`crate::Renderer`], and
///   the surface of the given window. The other windows get theirs back at their next
///   [`Self::set_window`].
/// * Managed textures with CPU copies are uploaded again. eframe enables those copies by
///   default (see [`epaint::TextureManager::set_retain_images`]). Owners of textures using
///   [`epaint::textures::TextureRetention::Recreate`] must provide their images again.
/// * Everything else made on the old device must be made again by its owner, on the new
///   [`RenderState`]: e.g. resources in [`crate::Renderer::callback_resources`], and native
///   textures registered with [`crate::Renderer::register_native_texture`].
///   [`Self::generation`] tells when. Old [`epaint::TextureId::User`] ids are not handed out
///   again, and drawing one that is not registered again only logs a warning.
///   [`crate::Renderer::update_egui_texture_from_wgpu_texture`] registers a texture again
///   under its old id.
///
/// The painter only watches devices it made: with [`crate::WgpuSetup::Existing`],
/// a lost device is detected when an upload fails, and is never replaced.
pub struct Painter {
    context: Context,
    config: WgpuConfiguration,
    options: RendererOptions,
    support_transparent_backbuffer: bool,
    screen_capture_state: Option<CaptureState>,

    /// Started on the first screenshot.
    #[cfg(not(target_arch = "wasm32"))]
    readback_waiter: Option<ReadbackWaiter>,

    instance: wgpu::Instance,
    render_state: Option<RenderState>,

    // Per viewport/window:
    depth_texture_view: ViewportIdMap<wgpu::TextureView>,
    msaa_texture_view: ViewportIdMap<wgpu::TextureView>,
    surfaces: ViewportIdMap<SurfaceState>,

    /// See [`LossState`].
    loss: Arc<LossState>,

    device_loss_wake: Option<Arc<dyn Fn() + Send + Sync>>,

    surface_retry_wake: Option<Arc<dyn Fn(ViewportId, Instant) + Send + Sync>>,

    acquisition: Acquisition,

    /// `Some` from when the painter notices a lost device until it is replaced.
    recovery: Option<Retry>,

    /// See [`Self::generation`].
    generation: u64,

    /// The `transparent` and `present_with_transaction` of the surfaces dropped by
    /// [`Self::recover`], given back to the surfaces made for the same viewports.
    surface_settings_to_restore: ViewportIdMap<(bool, bool)>,

    /// The first [`epaint::TextureId::User`] id the next renderer may hand out.
    ///
    /// The app may still hold ids of a replaced renderer.
    next_user_texture_id: u64,
}

// Compile-time check that `Painter` is `Send + Sync`.
// The Windows-only `TopmostVisual` can easily break this, so check it on Windows too.
#[cfg(not(target_arch = "wasm32"))]
const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Painter>();
};

impl Painter {
    /// Manages [`wgpu`] state, including surface state, required to render egui.
    ///
    /// Only the [`wgpu::Instance`] is initialized here. Device selection and the initialization
    /// of render + surface state is deferred until the painter is given its first window target
    /// via [`set_window()`](Self::set_window). (Ensuring that a device that's compatible with the
    /// native window is chosen)
    ///
    /// Before calling [`paint_and_update_textures()`](Self::paint_and_update_textures) a
    /// [`wgpu::Surface`] must be initialized (and corresponding render state) by calling
    /// [`set_window()`](Self::set_window) once you have
    /// a [`winit::window::Window`] with a valid `.raw_window_handle()`
    /// associated.
    pub async fn new(
        context: Context,
        config: WgpuConfiguration,
        support_transparent_backbuffer: bool,
        options: RendererOptions,
    ) -> Self {
        let instance = config.wgpu_setup.new_instance().await;

        Self {
            context,
            config,
            options,
            support_transparent_backbuffer,
            screen_capture_state: None,
            #[cfg(not(target_arch = "wasm32"))]
            readback_waiter: None,

            instance,
            render_state: None,

            depth_texture_view: Default::default(),
            surfaces: Default::default(),
            msaa_texture_view: Default::default(),

            loss: Default::default(),
            device_loss_wake: None,
            surface_retry_wake: None,
            acquisition: Default::default(),
            recovery: None,
            generation: 0,
            surface_settings_to_restore: Default::default(),
            next_user_texture_id: 0,
        }
    }

    /// Set before creating the first surface. Called by wgpu to wake a sleeping event loop
    /// when a device reports loss. The callback must only post an event, without entering egui
    /// or wgpu.
    #[doc(hidden)] // Used by eframe's native event loop.
    pub fn set_device_loss_wake(&mut self, wake: impl Fn() + Send + Sync + 'static) {
        self.device_loss_wake = Some(Arc::new(wake));
    }

    /// Schedule surface retries independently of egui's pass-scoped repaint requests.
    #[doc(hidden)] // Used by eframe's native event loop.
    pub fn set_surface_retry_wake(
        &mut self,
        wake: impl Fn(ViewportId, Instant) + Send + Sync + 'static,
    ) {
        self.surface_retry_wake = Some(Arc::new(wake));
    }

    fn schedule_surface_retry(&self, viewport_id: ViewportId, at: Instant) {
        if let Some(wake) = &self.surface_retry_wake {
            wake(viewport_id, at);
        } else {
            let delay = at.saturating_duration_since(Instant::now());
            self.context.request_repaint_after_for(delay, viewport_id);
        }
    }

    /// Is the device lost, and not replaced yet? See [`Self::recover`].
    pub fn device_lost(&self) -> bool {
        self.loss.lost() || self.recovery.is_some()
    }

    /// Does [`Self::recover`] have work to do? Same as [`Self::device_lost`].
    pub fn recovery_pending(&self) -> bool {
        self.device_lost()
    }

    /// When to call [`Self::recover`] again, if recovery is pending.
    ///
    /// Native event loops can use this deadline even if their regular egui repaint was
    /// advanced by another viewport or no UI pass is running.
    pub fn recovery_retry_at(&self) -> Option<Instant> {
        self.recovery
            .as_ref()
            .map(|recovery| recovery.next_try_at)
            .or_else(|| self.device_lost().then(Instant::now))
    }

    /// How many times [`Self::recover`] replaced a lost device.
    ///
    /// Starts at zero. When it changes, [`Self::render_state`] returns a new [`RenderState`]
    /// on a new device: make your own GPU resources again on it.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Starts a recovery if the device was lost, and requests a repaint to run it.
    ///
    /// Returns [`Self::device_lost`].
    fn notice_device_loss(&mut self) -> bool {
        if self.recovery.is_none() && self.loss.lost() {
            log::warn!("The wgpu device was lost. egui will make a new one.");
            self.recovery = Some(Retry {
                failed_attempts: 0,
                next_try_at: Instant::now(),
            });
            self.context.request_repaint_of(ViewportId::ROOT);
        }
        self.recovery.is_some()
    }

    /// Replaces a lost device, if [`Self::device_lost`].
    ///
    /// Call this once per frame, before running the UI, with any window that has a viewport.
    /// Not while painting another viewport: a frame must not span two devices.
    ///
    /// It never fails: when no device can be made yet, it returns
    /// [`RecoverOutcome::NotYet`] and tries again at a later call.
    /// See the docs of [`Painter`] for what is and isn't restored.
    pub async fn recover(
        &mut self,
        viewport_id: ViewportId,
        window: &Arc<winit::window::Window>,
    ) -> RecoverOutcome {
        profiling::scope!("Painter::recover"); // profile_function gives bad names for async functions

        if !self.notice_device_loss() {
            return RecoverOutcome::NotNeeded;
        }
        let Some(recovery) = &self.recovery else {
            return RecoverOutcome::NotNeeded;
        };
        let now = Instant::now();
        if now < recovery.next_try_at {
            return RecoverOutcome::NotYet;
        }

        // Retire the callbacks even if releasing the old device triggers one.
        self.loss.replace_device();
        self.release_device();

        match self.create_device(viewport_id, window).await {
            Ok(()) => {
                self.recovery = None;
                self.generation += 1;
                if let Some(render_state) = &self.render_state {
                    log::info!(
                        "Made a new wgpu device after the old one was lost: {}",
                        crate::adapter_info_summary(&render_state.adapter.get_info())
                    );
                }

                let textures = self.context.reupload_all_textures();
                log::debug!("Uploading {textures} egui textures again");

                self.context.request_repaint_of(ViewportId::ROOT);
                #[expect(clippy::iter_over_hash_type)] // Order doesn't matter here
                for id in self.surface_settings_to_restore.keys() {
                    self.context.request_repaint_of(*id);
                }
                RecoverOutcome::Recovered
            }
            Err(err) => {
                // Without a device, the next attempt starts from scratch again.
                self.loss.replace_device();
                self.release_device();

                let recovery = self.recovery.get_or_insert(Retry {
                    failed_attempts: 0,
                    next_try_at: now,
                });
                recovery.failed_attempts = recovery.failed_attempts.saturating_add(1);
                let delay = recovery_backoff(recovery.failed_attempts);
                recovery.next_try_at = Instant::now() + delay;
                // Warn for the first attempts, then about once a minute.
                let level = if recovery.failed_attempts <= 5
                    || recovery.failed_attempts.is_multiple_of(12)
                {
                    log::Level::Warn
                } else {
                    log::Level::Debug
                };
                log::log!(
                    level,
                    "Failed to make a new wgpu device after the old one was lost (attempt {}): {err}. Trying again in {delay:?}.",
                    recovery.failed_attempts
                );
                self.context
                    .request_repaint_after_for(delay, ViewportId::ROOT);
                RecoverOutcome::NotYet
            }
        }
    }

    /// Drops everything made on the current device, if any.
    fn release_device(&mut self) {
        #[expect(clippy::iter_over_hash_type)] // Order doesn't matter here
        for (id, surface) in &self.surfaces {
            self.surface_settings_to_restore
                .insert(*id, (surface.transparent, surface.present_with_transaction));
        }
        // Drop the surfaces before making new ones: some backends allow only one per window.
        self.surfaces.clear();
        self.acquisition.validation_failures.clear();
        self.depth_texture_view.clear();
        self.msaa_texture_view.clear();
        self.screen_capture_state = None;
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.readback_waiter = None;
        }
        if let Some(render_state) = self.render_state.take() {
            self.next_user_texture_id = self
                .next_user_texture_id
                .max(render_state.renderer.read().next_user_texture_id());
        }
    }

    /// Makes a new instance, adapter, device and renderer, and the surface of `window`.
    async fn create_device(
        &mut self,
        viewport_id: ViewportId,
        window: &Arc<winit::window::Window>,
    ) -> Result<(), String> {
        if matches!(self.config.wgpu_setup, crate::WgpuSetup::Existing(_)) {
            return Err(
                "the app gave egui its wgpu device (WgpuSetup::Existing), so egui can't make a new one"
                    .to_owned(),
            );
        }

        // A new instance sees the adapters as they are now: the old one may be gone,
        // or replaced (e.g. a new DXGI factory on DX12).
        self.instance = self.config.wgpu_setup.new_instance().await;

        // Use the startup path, including its fallback from a DirectComposition
        // visual to a normal HWND surface if adapter or device selection fails.
        self.add_window_surface(viewport_id, window, |instance| {
            Ok(instance.create_surface(Arc::clone(window))?)
        })
        .await
        .map_err(|err| err.to_string())?;
        if self.loss.lost()
            || self.surfaces.get(&viewport_id).is_some_and(|surface| {
                !surface.is_configured() && surface.width > 0 && surface.height > 0
            })
        {
            return Err("the new device could not configure the window surface".to_owned());
        }
        Ok(())
    }

    /// Makes `render_state` the current one, and watches its device.
    fn install_render_state(&mut self, render_state: RenderState) {
        if matches!(self.config.wgpu_setup, crate::WgpuSetup::CreateNew(_)) {
            watch_device(
                &self.loss,
                &render_state.device,
                self.device_loss_wake.clone(),
            );
        }
        render_state
            .renderer
            .write()
            .skip_user_texture_ids_below(self.next_user_texture_id);
        self.render_state = Some(render_state);
    }

    /// Gives a surface made after [`Self::recover`] the settings of the one it replaces.
    fn restore_surface_settings(&mut self, viewport_id: ViewportId) {
        if let Some((transparent, present_with_transaction)) =
            self.surface_settings_to_restore.remove(&viewport_id)
        {
            self.set_transparent(viewport_id, transparent);
            self.set_present_with_transaction(viewport_id, present_with_transaction);
        }
    }

    /// Get the [`RenderState`].
    ///
    /// Will return [`None`] if the render state has not been initialized yet.
    pub fn render_state(&self) -> Option<RenderState> {
        self.render_state.clone()
    }

    /// The requested surface configuration (present mode, frame latency).
    pub fn surface_config(&self) -> SurfaceConfig {
        self.config.surface
    }

    /// Change the surface configuration (present mode, frame latency) at runtime.
    ///
    /// All surfaces are reconfigured before the next paint.
    ///
    /// This is cheap to call every frame.
    pub fn set_surface_config(&mut self, surface_config: SurfaceConfig) {
        if self.config.surface == surface_config {
            return;
        }

        self.config.surface = surface_config;

        #[expect(clippy::iter_over_hash_type)]
        for surface in self.surfaces.values_mut() {
            surface.needs_reconfigure = true;
            surface.recreation.needed |= !surface.is_configured();
        }
    }

    /// Makes the surface of `viewport_id` keep its alpha, or makes it opaque again.
    ///
    /// A surface that keeps its alpha shows what is behind it where egui paints nothing or
    /// clears it. That is the window's background, or a view below egui's surface,
    /// e.g. an [`egui::EmbeddedView`] with [`egui::EmbeddedViewPlacement::Below`].
    ///
    /// Each surface starts out with the `support_transparent_backbuffer` passed to [`Self::new`].
    /// A surface that presents above the child windows always keeps its alpha, see
    /// `WgpuConfiguration::present_above_child_windows`.
    /// Call this after [`Self::set_window`] for the viewport, since it does nothing for a
    /// viewport that has no surface yet.
    ///
    /// The surface is reconfigured before the next paint.
    ///
    /// This is cheap to call every frame.
    pub fn set_transparent(&mut self, viewport_id: ViewportId, transparent: bool) {
        let Some(surface) = self.surfaces.get_mut(&viewport_id) else {
            return;
        };
        // The child windows only show through a surface with alpha.
        // DX12 can't change the alpha mode later anyway.
        let transparent = transparent || surface.topmost_visual.is_some();
        if surface.transparent == transparent {
            return;
        }

        surface.transparent = transparent;
        surface.needs_reconfigure = true;
    }

    /// Presents the frames of `viewport_id` together with the changes to the native views of
    /// its window, or stops doing so.
    ///
    /// Use this when a native view must move in step with what egui paints, e.g. an
    /// [`egui::EmbeddedView`]. Otherwise the frame can appear after the view has moved.
    ///
    /// On macOS with Metal, this sets
    /// [`presentsWithTransaction`](https://developer.apple.com/documentation/quartzcore/cametallayer/presentswithtransaction),
    /// and requires the `macos-window-resize-jitter-fix` feature. It adds a frame of latency.
    /// It does nothing on other platforms.
    ///
    /// Call this after [`Self::set_window`] for the viewport, since it does nothing for a
    /// viewport that has no surface yet.
    ///
    /// The surface is reconfigured before the next paint.
    ///
    /// This is cheap to call every frame.
    pub fn set_present_with_transaction(
        &mut self,
        viewport_id: ViewportId,
        present_with_transaction: bool,
    ) {
        let Some(surface) = self.surfaces.get_mut(&viewport_id) else {
            return;
        };
        if surface.present_with_transaction == present_with_transaction {
            return;
        }

        surface.present_with_transaction = present_with_transaction;
        surface.update_present_with_transaction();
        surface.needs_reconfigure = true;
    }

    fn present_mode(
        supported: &[wgpu::PresentMode],
        requested: wgpu::PresentMode,
    ) -> Option<wgpu::PresentMode> {
        use wgpu::PresentMode::{AutoNoVsync, AutoVsync, Fifo, FifoRelaxed, Immediate, Mailbox};

        // Match wgpu-core's automatic alternatives. An unavailable explicit mode
        // falls back to FIFO without changing the caller's stored preference.
        let alternatives: &[_] = match requested {
            AutoVsync => &[FifoRelaxed, Fifo],
            AutoNoVsync => &[Immediate, Mailbox, Fifo],
            _ if supported.contains(&requested) => return Some(requested),
            _ => &[Fifo],
        };
        alternatives
            .iter()
            .copied()
            .find(|mode| supported.contains(mode))
    }

    /// Prefer a mode that keeps alpha for transparent surfaces.
    fn alpha_mode(
        supported: &[wgpu::CompositeAlphaMode],
        transparent: bool,
    ) -> Option<wgpu::CompositeAlphaMode> {
        use wgpu::CompositeAlphaMode::{Auto, Inherit, Opaque, PostMultiplied, PreMultiplied};

        if transparent {
            if supported.contains(&PreMultiplied) {
                return Some(PreMultiplied);
            }
            if supported.contains(&PostMultiplied) {
                return Some(PostMultiplied);
            }
            log::debug!(
                "The active wgpu surface does not support premultiplied or postmultiplied alpha."
            );
        }

        // Some backends advertise Auto itself; wgpu-core otherwise resolves it
        // to Opaque or Inherit if available.
        (supported.contains(&Auto) || supported.contains(&Opaque) || supported.contains(&Inherit))
            .then_some(Auto)
    }

    /// Distinguishes incompatible capabilities from a failed configuration attempt.
    #[must_use]
    fn configure_surface(
        surface_state: &SurfaceState,
        render_state: &RenderState,
        config: &SurfaceConfig,
    ) -> SurfaceConfigurationStatus {
        profiling::function_scope!();

        let SurfaceConfig {
            present_mode,
            desired_maximum_frame_latency,
        } = *config;

        // Transaction presentation can hold a drawable until the transaction commits. Keep the
        // configured low-latency path normally, but use three Metal drawables while presenting
        // with a transaction. Otherwise the frame rate drops to a fraction.
        #[cfg(all(target_os = "macos", feature = "macos-window-resize-jitter-fix"))]
        let desired_maximum_frame_latency =
            if surface_state.resizing || surface_state.present_with_transaction {
                Some(desired_maximum_frame_latency.unwrap_or(2).max(2))
            } else {
                desired_maximum_frame_latency
            };

        if surface_state.width == 0 || surface_state.height == 0 {
            return SurfaceConfigurationStatus::Unconfigured;
        }
        let capabilities = surface_state
            .surface
            .get_capabilities(&render_state.adapter);
        if !SurfaceState::supports_render_target(&capabilities, render_state.target_format) {
            log::debug!("The surface doesn't support the active renderer's render target.");
            return SurfaceConfigurationStatus::Incompatible;
        }
        let Some(present_mode) = Self::present_mode(&capabilities.present_modes, present_mode)
        else {
            log::debug!(
                "The surface doesn't support the requested presentation mode or its fallbacks."
            );
            return SurfaceConfigurationStatus::Incompatible;
        };
        let Some(alpha_mode) =
            Self::alpha_mode(&capabilities.alpha_modes, surface_state.transparent)
        else {
            log::debug!("The surface doesn't support a compatible alpha mode.");
            return SurfaceConfigurationStatus::Incompatible;
        };
        let surf_config = wgpu::SurfaceConfiguration {
            usage: SurfaceState::REQUIRED_USAGE,
            format: render_state.target_format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: surface_state.width,
            height: surface_state.height,
            present_mode,
            alpha_mode,
            view_formats: vec![render_state.target_format],
            desired_maximum_frame_latency: desired_maximum_frame_latency.unwrap_or(2),
        };

        let configure = || {
            surface_state
                .surface
                .configure(&render_state.device, &surf_config);
        };
        #[cfg(not(target_arch = "wasm32"))]
        let status = validate_surface_configuration(&render_state.device, configure);
        #[cfg(target_arch = "wasm32")]
        let status = {
            configure();
            SurfaceConfigurationStatus::Configured
        };
        if status == SurfaceConfigurationStatus::Configured {
            surface_state.commit_topmost_visual();
        }
        status
    }

    /// Drop the existing [`wgpu::Surface`] for `viewport_id` and create a fresh one for the
    /// given window via [`wgpu::Instance::create_surface`], then configure it.
    ///
    /// Used to recover from [`wgpu::CurrentSurfaceTexture::Lost`], where reconfiguring the
    /// existing surface object cannot recover.
    fn recreate_surface(
        &mut self,
        viewport_id: ViewportId,
        window: &Arc<winit::window::Window>,
    ) -> Result<(), crate::WgpuError> {
        profiling::function_scope!();

        let Some(mut old_state) = self.surfaces.remove(&viewport_id) else {
            return Ok(());
        };
        let mut recreation = core::mem::take(&mut old_state.recreation);
        let SurfaceState {
            width,
            height,
            resizing,
            transparent,
            present_with_transaction,
            ..
        } = old_state;
        // Drop the old surface before creating the new one, because some backends allow only
        // one surface per window. For example, DirectComposition allows only one target per
        // window.
        drop(old_state);

        let (surface, topmost_visual) = match self.create_surface(Arc::clone(window)) {
            Ok(surface) => surface,
            Err(err) => {
                self.surface_settings_to_restore
                    .insert(viewport_id, (transparent, present_with_transaction));
                return Err(err);
            }
        };
        self.install_surface(
            surface,
            topmost_visual,
            viewport_id,
            width,
            height,
            resizing,
            transparent,
        );
        if let Some(state) = self.surfaces.get_mut(&viewport_id)
            && !state.is_configured()
            && width > 0
            && height > 0
            && !self.loss.lost()
        {
            if state.configuration == SurfaceConfigurationStatus::Incompatible
                && viewport_id == ViewportId::ROOT
                && matches!(self.config.wgpu_setup, crate::WgpuSetup::CreateNew(_))
            {
                // A fresh root surface cannot use the adapter; select one anew.
                self.loss.mark_lost(self.loss.device_serial());
            } else {
                // Keep other viewports on the current device while this surface retries.
                let at = recreation.defer(Instant::now());
                state.recreation = recreation;
                self.schedule_surface_retry(viewport_id, at);
            }
        }
        self.set_present_with_transaction(viewport_id, present_with_transaction);
        Ok(())
    }

    /// Creates the surface of `window`, and the visual it presents into if it presents above
    /// the child windows.
    fn create_surface(
        &self,
        window: Arc<winit::window::Window>,
    ) -> Result<(wgpu::Surface<'static>, Option<TopmostVisual>), crate::WgpuError> {
        #[cfg(all(target_os = "windows", feature = "windows-present-above-child-windows"))]
        if let Some((surface, topmost_visual)) = self.create_topmost_surface(&window) {
            return Ok((surface, Some(topmost_visual)));
        }
        Ok((self.instance.create_surface(window)?, None))
    }

    /// Creates a surface of `window` that presents above the child windows of the window, if
    /// `WgpuConfiguration::present_above_child_windows` asks for it.
    ///
    /// Returns `None` if it doesn't, or if egui can't present that way. Then the caller creates
    /// a normal surface.
    #[cfg(all(target_os = "windows", feature = "windows-present-above-child-windows"))]
    fn create_topmost_surface(
        &self,
        window: &winit::window::Window,
    ) -> Option<(wgpu::Surface<'static>, TopmostVisual)> {
        if !self.config.present_above_child_windows {
            return None;
        }
        // With `WgpuSetup::CreateNew`, the first surface decides the adapter.
        let adapter = match (&self.render_state, &self.config.wgpu_setup) {
            (Some(render_state), _) => Some(&render_state.adapter),
            (None, crate::WgpuSetup::Existing(existing)) => Some(&existing.adapter),
            (None, crate::WgpuSetup::CreateNew(_)) => None,
        };
        match TopmostVisual::create_surface(&self.instance, adapter, window) {
            Ok((surface, visual)) => {
                if let Some(render_state) = &self.render_state
                    && !SurfaceState::supports_render_target(
                        &surface.get_capabilities(&render_state.adapter),
                        render_state.target_format,
                    )
                {
                    return None;
                }
                Some((surface, visual))
            }
            Err(err) => {
                log::warn!(
                    "Can't present egui above the child windows of its window, so they \
                     cover egui: {err}"
                );
                None
            }
        }
    }

    /// Updates (or clears) the [`winit::window::Window`] associated with the [`Painter`]
    ///
    /// This creates a [`wgpu::Surface`] for the given Window (as well as initializing render
    /// state if needed) that is used for egui rendering.
    ///
    /// This must be called before trying to render via
    /// [`paint_and_update_textures`](Self::paint_and_update_textures)
    ///
    /// # Portability
    ///
    /// _In particular it's important to note that on Android a it's only possible to create
    /// a window surface between `Resumed` and `Paused` lifecycle events, and Winit will panic on
    /// attempts to query the raw window handle while paused._
    ///
    /// On Android [`set_window`](Self::set_window) should be called with `Some(window)` for each
    /// `Resumed` event and `None` for each `Paused` event. Currently, on all other platforms
    /// [`set_window`](Self::set_window) may be called with `Some(window)` as soon as you have a
    /// valid [`winit::window::Window`].
    ///
    /// # Errors
    /// If the provided wgpu configuration does not match an available device.
    pub async fn set_window(
        &mut self,
        viewport_id: ViewportId,
        window: Option<Arc<winit::window::Window>>,
    ) -> Result<(), crate::WgpuError> {
        profiling::scope!("Painter::set_window"); // profile_function gives bad names for async functions

        if let Some(window) = window {
            if self.device_lost() {
                // `Self::recover` makes the surfaces again, once it has a new device.
                return Ok(());
            }
            if !self.surfaces.contains_key(&viewport_id) {
                self.add_window_surface(viewport_id, &window, |instance| {
                    Ok(instance.create_surface(Arc::clone(&window))?)
                })
                .await?;
            }
        } else {
            log::warn!("No window - clearing all surfaces");
            self.surfaces.clear();
            self.acquisition.reset(viewport_id);
        }
        Ok(())
    }

    /// Updates (or clears) the [`winit::window::Window`] associated with the [`Painter`] without taking ownership of the window.
    ///
    /// Like [`set_window`](Self::set_window) except:
    ///
    /// # Safety
    /// The user is responsible for ensuring that the window is alive for as long as it is set.
    pub async unsafe fn set_window_unsafe(
        &mut self,
        viewport_id: ViewportId,
        window: Option<&winit::window::Window>,
    ) -> Result<(), crate::WgpuError> {
        profiling::scope!("Painter::set_window_unsafe"); // profile_function gives bad names for async functions

        if let Some(window) = window {
            if self.device_lost() {
                // `Self::recover` makes the surfaces again, once it has a new device.
                return Ok(());
            }
            if !self.surfaces.contains_key(&viewport_id) {
                self.add_window_surface(viewport_id, window, |instance| {
                    // SAFETY: The caller keeps `window` alive while it is set.
                    Ok(unsafe {
                        instance.create_surface_unsafe(wgpu::SurfaceTargetUnsafe::from_window(
                            &window,
                        )?)?
                    })
                })
                .await?;
            }
        } else {
            log::warn!("No window - clearing all surfaces");
            self.surfaces.clear();
            self.acquisition.reset(viewport_id);
        }
        Ok(())
    }

    /// Creates a surface for `window` and adds it as the surface of `viewport_id`.
    ///
    /// It presents above the child windows if the config asks for it. If no adapter can render
    /// to that surface, it uses `create_normal_surface` instead.
    async fn add_window_surface(
        &mut self,
        viewport_id: ViewportId,
        window: &winit::window::Window,
        create_normal_surface: impl FnOnce(
            &wgpu::Instance,
        ) -> Result<wgpu::Surface<'static>, crate::WgpuError>,
    ) -> Result<(), crate::WgpuError> {
        let size = surface_size(window);
        #[cfg(all(target_os = "windows", feature = "windows-present-above-child-windows"))]
        if let Some((surface, topmost_visual)) = self.create_topmost_surface(window) {
            // This only fails while creating the render state, before anything is installed.
            // So we can try again with a normal surface.
            match self
                .add_surface(surface, Some(topmost_visual), viewport_id, size)
                .await
            {
                Ok(()) => return Ok(()),
                Err(err) => log::warn!(
                    "No wgpu adapter can present egui above the child windows of its window, \
                     so they cover egui: {err}"
                ),
            }
        }
        let surface = create_normal_surface(&self.instance)?;
        self.add_surface(surface, None, viewport_id, size).await
    }

    async fn add_surface(
        &mut self,
        surface: wgpu::Surface<'static>,
        topmost_visual: Option<TopmostVisual>,
        viewport_id: ViewportId,
        size: winit::dpi::PhysicalSize<u32>,
    ) -> Result<(), crate::WgpuError> {
        if self.render_state.is_none() {
            let render_state =
                RenderState::create(&self.config, &self.instance, Some(&surface), self.options)
                    .await?;
            self.install_render_state(render_state);
        }
        self.install_surface(
            surface,
            topmost_visual,
            viewport_id,
            size.width,
            size.height,
            false,
            self.support_transparent_backbuffer,
        );
        self.restore_surface_settings(viewport_id);
        Ok(())
    }

    /// Inserts a freshly created surface into [`Self::surfaces`] and configures it.
    ///
    /// Render state must already be initialised before calling this.
    // NOTE: The same assumption is already required by `resize_and_generate_depth_texture_view_and_msaa_view`.
    #[expect(clippy::too_many_arguments)]
    fn install_surface(
        &mut self,
        surface: wgpu::Surface<'static>,
        topmost_visual: Option<TopmostVisual>,
        viewport_id: ViewportId,
        width: u32,
        height: u32,
        resizing: bool,
        transparent: bool,
    ) {
        // The child windows below a topmost visual only show through a surface with alpha.
        // `recreate_surface` can get a topmost visual where the old surface had none.
        let transparent = transparent || topmost_visual.is_some();
        self.surfaces.insert(
            viewport_id,
            SurfaceState {
                surface,
                topmost_visual,
                transparent,
                width,
                height,
                resizing,
                present_with_transaction: false,
                configuration: SurfaceConfigurationStatus::Unconfigured,
                needs_reconfigure: false,
                recreation: SurfaceRecreation::default(),
            },
        );
        let Some(width) = NonZeroU32::new(width) else {
            log::debug!("The window width was zero; skipping generate textures");
            return;
        };
        let Some(height) = NonZeroU32::new(height) else {
            log::debug!("The window height was zero; skipping generate textures");
            return;
        };
        self.resize_and_generate_depth_texture_view_and_msaa_view(viewport_id, width, height);
    }

    /// Returns the maximum texture dimension supported if known
    ///
    /// This API will only return a known dimension after `set_window()` has been called
    /// at least once, since the underlying device and render state are initialized lazily
    /// once we have a window (that may determine the choice of adapter/device).
    pub fn max_texture_side(&self) -> Option<usize> {
        self.render_state
            .as_ref()
            .map(|rs| rs.device.limits().max_texture_dimension_2d as usize)
    }

    fn resize_and_generate_depth_texture_view_and_msaa_view(
        &mut self,
        viewport_id: ViewportId,
        width_in_pixels: NonZeroU32,
        height_in_pixels: NonZeroU32,
    ) {
        profiling::function_scope!();

        let width = width_in_pixels.get();
        let height = height_in_pixels.get();

        let Some(render_state) = self.render_state.as_ref() else {
            return;
        };
        let Some(surface_state) = self.surfaces.get_mut(&viewport_id) else {
            return;
        };

        surface_state.width = width;
        surface_state.height = height;

        if surface_state.recreation.retry.is_some() {
            // The replacement attempt will use the latest dimensions.
            return;
        }
        surface_state.configuration = if self.loss.lost() {
            SurfaceConfigurationStatus::Unconfigured
        } else {
            Self::configure_surface(surface_state, render_state, &self.config.surface)
        };
        if !surface_state.is_configured() || self.loss.lost() {
            surface_state.recreation.needed = true;
            return;
        }

        if let Some(depth_format) = self.options.depth_stencil_format {
            self.depth_texture_view.insert(
                viewport_id,
                render_state
                    .device
                    .create_texture(&wgpu::TextureDescriptor {
                        label: Some("egui_depth_texture"),
                        size: wgpu::Extent3d {
                            width,
                            height,
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: self.options.msaa_samples.max(1),
                        dimension: wgpu::TextureDimension::D2,
                        format: depth_format,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                            | wgpu::TextureUsages::TEXTURE_BINDING,
                        view_formats: &[depth_format],
                    })
                    .create_view(&wgpu::TextureViewDescriptor::default()),
            );
        }

        if let Some(render_state) = (self.options.msaa_samples > 1)
            .then_some(self.render_state.as_ref())
            .flatten()
        {
            let texture_format = render_state.target_format;
            self.msaa_texture_view.insert(
                viewport_id,
                render_state
                    .device
                    .create_texture(&wgpu::TextureDescriptor {
                        label: Some("egui_msaa_texture"),
                        size: wgpu::Extent3d {
                            width,
                            height,
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: self.options.msaa_samples.max(1),
                        dimension: wgpu::TextureDimension::D2,
                        format: texture_format,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                        view_formats: &[texture_format],
                    })
                    .create_view(&wgpu::TextureViewDescriptor::default()),
            );
        }
    }

    /// Handles changes of the resizing state.
    ///
    /// Should be called prior to the first [`Painter::on_window_resized`] call and after the last in
    /// the chain. Used to apply platform-specific logic, e.g. OSX Metal window resize jitter fix.
    pub fn on_window_resize_state_change(&mut self, viewport_id: ViewportId, resizing: bool) {
        profiling::function_scope!();

        let Some(state) = self.surfaces.get_mut(&viewport_id) else {
            return;
        };
        if state.resizing == resizing {
            if resizing {
                log::debug!(
                    "Painter::on_window_resize_state_change() redundant call while resizing"
                );
            } else {
                log::debug!(
                    "Painter::on_window_resize_state_change() redundant call after resizing"
                );
            }
            return;
        }

        // Set before reconfiguring so macOS live resize uses the temporary latency bump above.
        state.resizing = resizing;
        state.update_present_with_transaction();

        #[cfg(all(target_os = "macos", feature = "macos-window-resize-jitter-fix"))]
        if let Some(render_state) = &self.render_state
            && state.is_configured()
            && !self.loss.lost()
        {
            state.configuration =
                Self::configure_surface(state, render_state, &self.config.surface);
            state.recreation.needed |= !state.is_configured();
        }
    }

    pub fn on_window_resized(
        &mut self,
        viewport_id: ViewportId,
        width_in_pixels: NonZeroU32,
        height_in_pixels: NonZeroU32,
    ) {
        profiling::function_scope!();

        if self.surfaces.contains_key(&viewport_id) {
            self.resize_and_generate_depth_texture_view_and_msaa_view(
                viewport_id,
                width_in_pixels,
                height_in_pixels,
            );
        } else if self.device_lost() {
            // The surface is made at the window's size once there is a new device.
        } else {
            log::warn!(
                "Ignoring window resize notification with no surface created via Painter::set_window()"
            );
        }
    }

    /// Returns two things:
    ///
    /// The approximate number of seconds spent on vsync-waiting (if any),
    /// and the captures captured screenshot if it was requested.
    ///
    /// If `capture_data` isn't empty, a screenshot will be captured.
    /// Its callbacks run once the GPU is done with the frame, usually on a background thread.
    #[expect(clippy::too_many_arguments)]
    pub fn paint_and_update_textures(
        &mut self,
        viewport_id: ViewportId,
        pixels_per_point: f32,
        clear_color: [f32; 4],
        clipped_primitives: &[epaint::ClippedPrimitive],
        textures_delta: &mut epaint::textures::TexturesDelta,
        capture_data: Vec<egui::ScreenshotCallback>,
        window: &Arc<winit::window::Window>,
    ) -> f32 {
        profiling::function_scope!();

        /// Guard to ensure that commands are always submitted to the renderer queue
        /// so that calls to [`write_buffer()`](https://docs.rs/wgpu/latest/wgpu/struct.Queue.html#method.write_buffer)
        /// are completed even if we take a codepath which doesn't submit commands and avoids
        /// internal buffers growing indefinitely.
        ///
        /// This may happen, for example, if no output frame is resolved.
        /// See <https://github.com/emilk/egui/pull/7928> for full context.
        struct RendererQueueGuard<'q> {
            queue: &'q wgpu::Queue,
            commands_submitted: bool,
        }

        impl Drop for RendererQueueGuard<'_> {
            fn drop(&mut self) {
                // Only submit an empty command buffer array if no commands were
                // explicitly submitted.
                if !self.commands_submitted {
                    self.queue.submit([]);
                }
            }
        }

        let capture = !capture_data.is_empty();
        let mut vsync_sec = 0.0;

        // Paint nothing while the device is lost: `Self::recover` replaces it before the next
        // frame. The texture deltas stay in `textures_delta` until then.
        if self.notice_device_loss() {
            return vsync_sec;
        }

        let Some(render_state) = &self.render_state else {
            return vsync_sec;
        };

        // A device destroyed with `wgpu::Device::destroy` reports its loss at the next poll.
        // Poll before making anything on it, since using a resource made after the loss is a
        // validation error. A device lost in the driver reports it at once.
        if let Err(err) = render_state.device.poll(wgpu::PollType::Poll) {
            log::debug!("Polling the wgpu device failed: {err}");
        }
        if self.notice_device_loss() {
            return vsync_sec;
        }

        // `Lost` or an incompatible surface configuration can be local to this window.
        if self
            .surfaces
            .get(&viewport_id)
            .is_some_and(|s| s.recreation.is_due(Instant::now()))
            && let Err(err) = self.recreate_surface(viewport_id, window)
        {
            log::error!("Failed to recreate surface for {viewport_id:?}: {err}");
            // The next set_window can attach a new surface. An idle window
            // needs an explicit redraw for that to happen.
            self.schedule_surface_retry(viewport_id, Instant::now() + recovery_backoff(1));
        }
        if self.notice_device_loss() {
            return vsync_sec;
        }
        let Some(render_state) = &self.render_state else {
            return vsync_sec;
        };

        let mut render_queue_guard = RendererQueueGuard {
            queue: &render_state.queue,
            commands_submitted: false,
        };

        // Texture deltas belong to the shared renderer. A child with no usable
        // surface can still be the viewport that receives a managed texture upload.
        let mut renderer = render_state.renderer.write();
        #[expect(clippy::iter_over_hash_type)] // Order doesn't matter here
        for (id, image_deltas) in textures_delta.set.drain() {
            for image_delta in image_deltas {
                renderer.update_texture(
                    &render_state.device,
                    &render_state.queue,
                    id,
                    &image_delta,
                );
            }
        }

        let Some(surface_state) = self.surfaces.get_mut(&viewport_id) else {
            return vsync_sec;
        };
        if !surface_state.is_configured() {
            return vsync_sec;
        }

        let mut encoder =
            render_state
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("encoder"),
                });

        // Upload all resources for the GPU.
        let screen_descriptor = renderer::ScreenDescriptor {
            size_in_pixels: [surface_state.width, surface_state.height],
            pixels_per_point,
        };

        let user_cmd_bufs = renderer.update_buffers(
            &render_state.device,
            &render_state.queue,
            &mut encoder,
            clipped_primitives,
            &screen_descriptor,
        );
        let upload_failed = renderer.upload_failed();
        drop(renderer);
        if upload_failed {
            // `Self::recover` replaces the device and uploads the textures again.
            drop(render_queue_guard);
            self.loss.mark_lost(self.loss.device_serial());
            self.notice_device_loss();
            return vsync_sec;
        }

        if surface_state.needs_reconfigure {
            surface_state.needs_reconfigure = false;
            surface_state.configuration =
                Self::configure_surface(surface_state, render_state, &self.config.surface);
            if !surface_state.is_configured() {
                surface_state.recreation.needed = true;
                self.context.request_repaint_of(viewport_id);
                return vsync_sec;
            }
        }

        let output_frame = {
            profiling::scope!("get_current_texture");
            // This is what vsync-waiting happens on my Mac.
            let start = web_time::Instant::now();
            let output_frame = surface_state.surface.get_current_texture();
            vsync_sec += start.elapsed().as_secs_f32();
            output_frame
        };

        // `None` when there is no frame to present to. A capture is rendered to its own
        // texture and copied back to the cpu, so it is served even then — that is how a hidden
        // window, which the compositor gives no surface texture, is screenshotted at all.
        let output_frame = match output_frame {
            wgpu::CurrentSurfaceTexture::Success(frame) => {
                self.acquisition.reset(viewport_id);
                Some(frame)
            }
            wgpu::CurrentSurfaceTexture::Suboptimal(frame) => {
                self.acquisition.reset(viewport_id);
                surface_state.needs_reconfigure = true;
                Some(frame)
            }
            other => {
                // A single validation status does not identify a lost device.
                if self.loss.lost() {
                    drop(render_queue_guard);
                    self.notice_device_loss();
                    return vsync_sec;
                }
                let Some(action) =
                    self.acquisition
                        .surface_error_action(viewport_id, &other, &self.config)
                else {
                    self.loss.mark_lost(self.loss.device_serial());
                    drop(render_queue_guard);
                    self.notice_device_loss();
                    return vsync_sec;
                };
                if matches!(other, wgpu::CurrentSurfaceTexture::Validation)
                    && matches!(self.config.wgpu_setup, crate::WgpuSetup::CreateNew(_))
                {
                    self.context.request_repaint_of(viewport_id);
                }
                match action {
                    SurfaceErrorAction::Reconfigure => {
                        surface_state.configuration = Self::configure_surface(
                            surface_state,
                            render_state,
                            &self.config.surface,
                        );
                        surface_state.recreation.needed = !surface_state.is_configured();
                        self.context.request_repaint_of(viewport_id);
                        if !surface_state.is_configured() {
                            return vsync_sec;
                        }
                    }
                    SurfaceErrorAction::RecreateSurface => {
                        // Because of ownership, I could not find an easy way to do a full recovery here,
                        // as that would involve dropping the old surface and creating a new one.
                        // For now, we defer the recreation to the beginning of the next frame (which
                        // we ensure to arrive via `request_repaint_of`). A cleaner solution would be
                        // to untangle the ownership of `RenderState`.
                        surface_state.recreation.needed = true;
                        self.context.request_repaint_of(viewport_id);
                    }
                    SurfaceErrorAction::SkipFrame => {}
                }
                if !capture {
                    return vsync_sec;
                }
                None
            }
        };

        let mut capture_buffer = None;
        {
            let renderer = render_state.renderer.read();

            let target_texture = if capture {
                // The frame we would have presented decides the capture, when there is one.
                // Without it we have only the surface we configured, which is the same thing
                // as long as no resize is in flight.
                let (size, format) = match &output_frame {
                    Some(output_frame) => {
                        (output_frame.texture.size(), output_frame.texture.format())
                    }
                    None => (
                        wgpu::Extent3d {
                            width: surface_state.width,
                            height: surface_state.height,
                            depth_or_array_layers: 1,
                        },
                        render_state.target_format,
                    ),
                };
                if size.width == 0 || size.height == 0 {
                    log::warn!("Cannot capture a screenshot of a zero-sized surface");
                    return vsync_sec;
                }

                let capture_state = self
                    .screen_capture_state
                    .get_or_insert_with(|| CaptureState::new(&render_state.device, size, format));
                capture_state.update(&render_state.device, size);

                &capture_state.texture
            } else if let Some(output_frame) = &output_frame {
                &output_frame.texture
            } else {
                // Unreachable: without a frame to present to, and with nothing to capture,
                // we returned above.
                return vsync_sec;
            };
            let target_view = target_texture.create_view(&wgpu::TextureViewDescriptor::default());

            let (view, resolve_target) = (self.options.msaa_samples > 1)
                .then_some(self.msaa_texture_view.get(&viewport_id))
                .flatten()
                .map_or((&target_view, None), |texture_view| {
                    (texture_view, Some(&target_view))
                });

            let render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("egui_render"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    resolve_target,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: clear_color[0] as f64,
                            g: clear_color[1] as f64,
                            b: clear_color[2] as f64,
                            a: clear_color[3] as f64,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: self.depth_texture_view.get(&viewport_id).map(|view| {
                    wgpu::RenderPassDepthStencilAttachment {
                        view,
                        depth_ops: self
                            .options
                            .depth_stencil_format
                            .is_some_and(|depth_stencil_format| {
                                depth_stencil_format.has_depth_aspect()
                            })
                            .then_some(wgpu::Operations {
                                load: wgpu::LoadOp::Clear(1.0),
                                // It is very unlikely that the depth buffer is needed after egui finished rendering
                                // so no need to store it. (this can improve performance on tiling GPUs like mobile chips or Apple Silicon)
                                store: wgpu::StoreOp::Discard,
                            }),
                        stencil_ops: self
                            .options
                            .depth_stencil_format
                            .is_some_and(|depth_stencil_format| {
                                depth_stencil_format.has_stencil_aspect()
                            })
                            .then_some(wgpu::Operations {
                                load: wgpu::LoadOp::Clear(0),
                                store: wgpu::StoreOp::Discard,
                            }),
                    }
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            // Forgetting the pass' lifetime means that we are no longer compile-time protected from
            // runtime errors caused by accessing the parent encoder before the render pass is dropped.
            // Since we don't pass it on to the renderer, we should be perfectly safe against this mistake here!
            renderer.render(
                &mut render_pass.forget_lifetime(),
                clipped_primitives,
                &screen_descriptor,
            );

            if capture && let Some(capture_state) = &mut self.screen_capture_state {
                capture_buffer = Some(capture_state.copy_textures(
                    &render_state.device,
                    output_frame.as_ref(),
                    &mut encoder,
                ));
            }
        }

        let encoded = {
            profiling::scope!("CommandEncoder::finish");
            encoder.finish()
        };

        // Submit the commands: both the main buffer and user-defined ones.
        let submission = {
            profiling::scope!("Queue::submit");
            // wgpu doesn't document where vsync can happen. Maybe here?
            let start = web_time::Instant::now();
            let submission = render_state
                .queue
                .submit(core::iter::chain(user_cmd_bufs, [encoded]));
            vsync_sec += start.elapsed().as_secs_f32();
            submission
        };

        // Ensure that the queue guard does not do unnecessary work when dropped
        render_queue_guard.commands_submitted = true;

        // Free textures marked for destruction **after** queue submit since they might still be used in the current frame.
        // Calling `wgpu::Texture::destroy` on a texture that is still in use would invalidate the command buffer(s) it is used in.
        // However, once we called `wgpu::Queue::submit`, it is up for wgpu to determine how long the underlying gpu resource has to live.
        {
            let mut renderer = render_state.renderer.write();
            #[expect(clippy::iter_over_hash_type)] // Order doesn't matter here
            for id in textures_delta.free.drain() {
                renderer.free_texture(&id);
            }
        }

        let reads_back_capture = if let Some(capture_buffer) = capture_buffer
            && let Some(screen_capture_state) = &mut self.screen_capture_state
        {
            screen_capture_state.read_screen_rgba(capture_buffer, capture_data);
            true
        } else {
            false
        };

        if let Some(output_frame) = output_frame {
            window.pre_present_notify();

            profiling::scope!("present");
            // wgpu doesn't document where vsync can happen. Maybe here?
            let start = web_time::Instant::now();
            render_state.queue.present(output_frame);
            vsync_sec += start.elapsed().as_secs_f32();
        }

        cfg_select! {
            not(target_arch = "wasm32") => {
                if reads_back_capture {
                    if self.readback_waiter.is_none() {
                        match ReadbackWaiter::new(render_state.device.clone()) {
                            Ok(waiter) => self.readback_waiter = Some(waiter),
                            Err(err) => log::warn!("Failed to start the screenshot readback thread: {err}"),
                        }
                    }
                    let sent = self
                        .readback_waiter
                        .as_ref()
                        .is_some_and(|waiter| waiter.submissions.send(submission.clone()).is_ok());
                    if !sent {
                        // Without the thread, wait here. That blocks painting, but the screenshot still arrives.
                        wait_for_readback(&render_state.device, submission);
                    }
                }
            }
            _ => {
                // The browser runs the readback callbacks by itself.
                _ = (reads_back_capture, submission);
            }
        }

        // A device lost while painting reported it in a callback: start the recovery.
        drop(render_queue_guard);
        self.notice_device_loss();

        vsync_sec
    }

    pub fn gc_viewports(&mut self, active_viewports: &ViewportIdSet) {
        self.surface_settings_to_restore
            .retain(|id, _| active_viewports.contains(id));
        self.acquisition
            .validation_failures
            .retain(|id, _| active_viewports.contains(id));
        self.surfaces.retain(|id, _| active_viewports.contains(id));
        self.depth_texture_view
            .retain(|id, _| active_viewports.contains(id));
        self.msaa_texture_view
            .retain(|id, _| active_viewports.contains(id));
    }

    /// Call when the app shuts down.
    ///
    /// Losing the device after this, e.g. because it is destroyed, is not treated as a loss.
    #[expect(clippy::needless_pass_by_ref_mut)] // Keep the signature.
    pub fn destroy(&mut self) {
        self.loss.shut_down();
    }
}

/// The size a window's surface should have: the area egui lays out over.
///
/// That is [`winit::window::Window::inner_size`], except on iOS where it is
/// [`winit::window::Window::outer_size`]: there `inner_size` is only the safe area, while
/// `egui_winit::screen_size_in_pixels` lays egui out over the whole screen. A surface sized
/// to the safe area would be stretched over the screen by the OS.
pub fn surface_size(window: &winit::window::Window) -> winit::dpi::PhysicalSize<u32> {
    if cfg!(target_os = "ios") {
        window.outer_size()
    } else {
        window.inner_size()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    #[expect(clippy::print_stderr)] // Explain the skip on hosts without a GPU adapter.
    fn native_surface_validation_scope_catches_wgpu_validation() {
        let config = WgpuConfiguration::default();
        let instance = pollster::block_on(config.wgpu_setup.new_instance());
        let render_state = match pollster::block_on(RenderState::create(
            &config,
            &instance,
            None,
            RendererOptions::PREDICTABLE,
        )) {
            Ok(render_state) => render_state,
            Err(err) => {
                eprintln!("Skipping: no wgpu device: {err}");
                return;
            }
        };
        let loss = Arc::new(LossState::default());
        let device = &render_state.device;
        watch_device(&loss, device, None);

        // A zero-width texture uses the same native wgpu error sink as surface configuration.
        // This exercises delivery without requiring a main-thread window or a driver failure.
        let create_texture = |width| {
            drop(device.create_texture(&wgpu::TextureDescriptor {
                label: Some("surface validation scope test"),
                size: wgpu::Extent3d {
                    width,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            }));
        };
        assert!(matches!(
            validate_surface_configuration(device, || create_texture(0)),
            SurfaceConfigurationStatus::ValidationFailed
        ));
        assert!(matches!(
            validate_surface_configuration(device, || create_texture(1)),
            SurfaceConfigurationStatus::Configured
        ));
        assert!(!loss.lost());
    }

    #[test]
    fn successful_root_acquires_do_not_reset_a_childs_validation_failures() {
        let mut acquisition = Acquisition::default();
        let config = WgpuConfiguration::default();
        let root = ViewportId::ROOT;
        let child = ViewportId::from_hash_of("child");
        let validation = wgpu::CurrentSurfaceTexture::Validation;
        for _ in 0..2 {
            assert!(
                acquisition
                    .surface_error_action(child, &validation, &config)
                    .is_some()
            );
            acquisition.reset(root);
        }
        assert!(
            acquisition
                .surface_error_action(child, &validation, &config)
                .is_none()
        );
        acquisition.reset(child);
        assert!(
            acquisition
                .surface_error_action(child, &validation, &config)
                .is_some()
        );
    }

    #[test]
    fn third_validation_requests_device_recovery_after_two_surface_replacements() {
        let calls = Arc::new(AtomicU64::new(0));
        let handler_calls = Arc::clone(&calls);
        let config = WgpuConfiguration {
            on_surface_status: Arc::new(move |status| {
                assert!(matches!(status, wgpu::CurrentSurfaceTexture::Validation));
                handler_calls.fetch_add(1, Ordering::Relaxed);
                SurfaceErrorAction::RecreateSurface
            }),
            ..Default::default()
        };
        let mut acquisition = Acquisition::default();
        let child = ViewportId::from_hash_of("child");
        let validation = wgpu::CurrentSurfaceTexture::Validation;
        for _ in 0..2 {
            let action = acquisition.surface_error_action(child, &validation, &config);
            assert!(matches!(action, Some(SurfaceErrorAction::RecreateSurface)));
            // A fresh surface starts with no recreation pending. The acquisition
            // history belongs to the viewport on this device, so it is not reset.
            let replacement = SurfaceRecreation::default();
            assert!(!replacement.is_due(Instant::now()));
        }
        assert!(
            acquisition
                .surface_error_action(child, &validation, &config)
                .is_none()
        );
        assert_eq!(calls.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn unconfigured_surface_rechecks_capabilities_only_when_backoff_expires() {
        let mut recreation = SurfaceRecreation {
            needed: true,
            ..Default::default()
        };
        let mut now = Instant::now();
        for millis in [250, 500, 1000, 2000, 5000, 5000] {
            assert!(recreation.is_due(now));
            let at = recreation.defer(now);
            assert_eq!(at - now, Duration::from_millis(millis));
            assert!(!recreation.is_due(now));
            assert!(!recreation.is_due(at.checked_sub(Duration::from_millis(1)).unwrap()));
            assert!(recreation.is_due(at));
            now = at;
        }
        // A successfully configured replacement drops the old retry state.
        assert!(!SurfaceRecreation::default().is_due(now));
    }

    #[test]
    fn a_surface_can_be_incompatible_with_the_shared_render_format() {
        let mut capabilities = wgpu::SurfaceCapabilities::default();
        let format = wgpu::TextureFormat::Rgba8Unorm;
        assert!(!SurfaceState::supports_render_target(&capabilities, format));
        capabilities.present_modes.push(wgpu::PresentMode::Fifo);
        capabilities.formats.push(wgpu::TextureFormat::Bgra8Unorm);
        assert!(!SurfaceState::supports_render_target(&capabilities, format));
        capabilities.formats.push(format);
        assert!(SurfaceState::supports_render_target(&capabilities, format));
        capabilities.usages = wgpu::TextureUsages::COPY_DST;
        assert!(!SurfaceState::supports_render_target(&capabilities, format));
    }

    #[test]
    fn explicit_present_mode_uses_fifo_only_when_unavailable() {
        use wgpu::PresentMode::{Fifo, Immediate, Mailbox};

        assert_eq!(
            Painter::present_mode(&[Fifo, Mailbox], Mailbox),
            Some(Mailbox)
        );
        assert_eq!(Painter::present_mode(&[Fifo], Mailbox), Some(Fifo));
        assert_eq!(Painter::present_mode(&[Immediate], Mailbox), None);
    }

    #[test]
    fn automatic_present_modes_follow_wgpu_preference_order() {
        use wgpu::PresentMode::{AutoNoVsync, AutoVsync, Fifo, FifoRelaxed, Immediate, Mailbox};

        let modes = [Fifo, FifoRelaxed, Mailbox, Immediate];
        assert_eq!(Painter::present_mode(&modes, AutoVsync), Some(FifoRelaxed));
        assert_eq!(Painter::present_mode(&modes, AutoNoVsync), Some(Immediate));
        assert_eq!(
            Painter::present_mode(&modes[..3], AutoNoVsync),
            Some(Mailbox)
        );
        assert_eq!(Painter::present_mode(&modes[..2], AutoNoVsync), Some(Fifo));
        assert_eq!(Painter::present_mode(&[Fifo], AutoVsync), Some(Fifo));
        assert_eq!(Painter::present_mode(&[], AutoVsync), None);
    }

    #[test]
    fn alpha_mode_is_selected_from_current_capabilities() {
        use wgpu::CompositeAlphaMode::{Auto, Inherit, Opaque, PostMultiplied, PreMultiplied};

        let modes = [Opaque, PostMultiplied, PreMultiplied];
        assert_eq!(Painter::alpha_mode(&modes, true), Some(PreMultiplied));
        assert_eq!(Painter::alpha_mode(&modes[..2], true), Some(PostMultiplied));
        assert_eq!(Painter::alpha_mode(&[Opaque], true), Some(Auto));
        assert_eq!(Painter::alpha_mode(&modes, false), Some(Auto));
        assert_eq!(Painter::alpha_mode(&[Inherit], false), Some(Auto));
        assert_eq!(Painter::alpha_mode(&[Auto], false), Some(Auto));
        assert_eq!(Painter::alpha_mode(&[], false), None);
    }

    #[test]
    fn recovery_backoff_grows_to_five_seconds_and_stays_there() {
        let delays: Vec<Duration> = (0..8).map(recovery_backoff).collect();
        assert_eq!(delays[0], Duration::ZERO, "the first attempt is immediate");
        assert!(delays.is_sorted(), "{delays:?}");
        assert_eq!(delays[7], Duration::from_secs(5));
        assert_eq!(recovery_backoff(u32::MAX), Duration::from_secs(5));
    }

    #[test]
    fn callbacks_of_a_replaced_device_are_ignored() {
        let loss = LossState::default();
        let retired = loss.device_serial();
        assert!(loss.mark_lost(retired));
        assert!(loss.lost());
        loss.replace_device();
        let current = loss.device_serial();
        assert_ne!(retired, current);
        assert!(
            !loss.mark_lost(retired),
            "a late callback cannot mark the new device lost"
        );
        assert!(!loss.lost());
        assert!(loss.mark_lost(current));
        assert!(!loss.mark_lost(current), "wake once per loss");
        assert!(loss.lost());
    }

    #[test]
    fn a_device_destroyed_at_shutdown_is_not_a_loss() {
        let loss = LossState::default();
        loss.shut_down();
        assert!(!loss.mark_lost(loss.device_serial()));
        assert!(!loss.lost());
    }
}
