use crate::{ImageData, ImageDelta, TextureId};
use ahash::{HashMap, HashSet};
use core::mem;
use smallvec::{SmallVec, smallvec};

// ----------------------------------------------------------------------------

/// Low-level manager for allocating textures.
///
/// Communicates with the painting subsystem using [`Self::take_delta`].
#[derive(Default)]
pub struct TextureManager {
    /// We allocate texture id:s linearly.
    next_id: u64,

    /// Information about currently allocated textures.
    metas: ahash::HashMap<TextureId, TextureMeta>,

    /// Whether to keep a CPU copy of textures that use the manager's default.
    ///
    /// See [`Self::set_retain_images`].
    retain_images: bool,

    /// The current contents of textures retained for re-upload.
    ///
    /// Partial updates are applied to these copies, so they always match what the painter
    /// was told to upload. [`Self::request_full_reupload`] uses them to restore the textures
    /// in a new painter, e.g. after a lost GPU device.
    images: ahash::HashMap<TextureId, ImageData>,

    delta: TexturesDelta,
}

impl TextureManager {
    /// Allocate a new texture.
    ///
    /// The given name can be useful for later debugging.
    ///
    /// The returned [`TextureId`] will be [`TextureId::Managed`], with an index
    /// starting from zero and increasing with each call to [`Self::alloc`].
    ///
    /// The first texture you allocate will be `TextureId::Managed(0) == TextureId::default()` and
    /// MUST have a white pixel at (0,0) ([`crate::WHITE_UV`]).
    ///
    /// The texture is given a retain-count of `1`, requiring one call to [`Self::free`] to free it.
    pub fn alloc(&mut self, name: String, image: ImageData, options: TextureOptions) -> TextureId {
        self.alloc_with_retention(name, image, options, TextureRetention::Default)
    }

    /// Allocate a texture with an explicit policy for retaining its CPU image.
    ///
    /// See [`Self::alloc`] for the requirements on the first texture.
    pub fn alloc_with_retention(
        &mut self,
        name: String,
        image: ImageData,
        options: TextureOptions,
        retention: TextureRetention,
    ) -> TextureId {
        let id = TextureId::Managed(self.next_id);
        self.next_id += 1;

        self.metas.entry(id).or_insert_with(|| TextureMeta {
            name,
            resolution: image.resolution(),
            bytes_per_pixel: image.bytes_per_pixel(),
            retain_count: 1,
            options,
            retention,
        });

        if self.retain_images && retention == TextureRetention::Default {
            self.images.insert(id, image.clone());
        }
        self.delta.push(id, ImageDelta::full(image, options));
        id
    }

    /// Assign a new image to an existing texture,
    /// or update a region of it.
    pub fn set(&mut self, id: TextureId, delta: ImageDelta) {
        if let Some(meta) = self.metas.get_mut(&id) {
            if let Some(pos) = delta.pos {
                let size = delta.image.resolution();
                let fits = (0..2).all(|axis| {
                    pos[axis] <= meta.resolution[axis]
                        && size[axis] <= meta.resolution[axis] - pos[axis]
                });
                if !fits {
                    debug_assert!(
                        false,
                        "Partial texture update is outside the bounds of texture {id:?}",
                    );
                    return;
                }
            } else {
                // whole update
                meta.resolution = delta.image.resolution();
                meta.bytes_per_pixel = delta.image.bytes_per_pixel();
            }
            meta.options = delta.options;
            if self.retain_images && meta.retention == TextureRetention::Default {
                if let Some(pos) = delta.pos {
                    if let Some(image) = self.images.get_mut(&id) {
                        apply_partial_delta(image, pos, &delta.image);
                    }
                } else {
                    self.images.insert(id, delta.image.clone());
                }
            }
            self.delta.push(id, delta);
        } else {
            debug_assert!(false, "Tried setting texture {id:?} which is not allocated");
        }
    }

    /// Free an existing texture.
    pub fn free(&mut self, id: TextureId) {
        if let std::collections::hash_map::Entry::Occupied(mut entry) = self.metas.entry(id) {
            let meta = entry.get_mut();
            meta.retain_count -= 1;
            if meta.retain_count == 0 {
                entry.remove();
                self.images.remove(&id);
                self.delta.free(id);
            }
        } else {
            debug_assert!(false, "Tried freeing texture {id:?} which is not allocated");
        }
    }

    /// Increase the retain-count of the given texture.
    ///
    /// For each time you call [`Self::retain`] you must call [`Self::free`] on additional time.
    pub fn retain(&mut self, id: TextureId) {
        if let Some(meta) = self.metas.get_mut(&id) {
            meta.retain_count += 1;
        } else {
            debug_assert!(
                false,
                "Tried retaining texture {id:?} which is not allocated",
            );
        }
    }

    /// Keep CPU copies of textures that use [`TextureRetention::Default`], or stop doing so.
    ///
    /// Off by default. With it on, [`Self::request_full_reupload`] can restore these textures
    /// in a new painter, e.g. after a lost GPU device, including the font atlas.
    /// The cost is memory: about the size of the retained textures.
    /// The copies share their pixels with the images given to [`Self::alloc`] and
    /// [`Self::set`] until a partial update changes them.
    ///
    /// Turn it on before allocating textures: a texture allocated while it is off has no copy
    /// until its next whole update. Turning it off drops all the copies.
    pub fn set_retain_images(&mut self, retain_images: bool) {
        self.retain_images = retain_images;
        if !retain_images {
            self.images.clear();
        }
    }

    /// Does this keep CPU copies by default? See [`Self::set_retain_images`].
    pub fn retains_images(&self) -> bool {
        self.retain_images
    }

    /// The CPU copy of a texture, if [`Self::set_retain_images`] is on and it has one.
    pub fn retained_image(&self, id: TextureId) -> Option<&ImageData> {
        self.images.get(&id)
    }

    /// Queue a whole upload of every allocated texture that has a CPU copy.
    ///
    /// Use this when the painter lost its textures while this manager stayed alive,
    /// e.g. after the GPU device was lost and a new one was made.
    /// It replaces every queued `set` of the next [`Self::take_delta`] with one whole delta per
    /// texture, from the copy kept by [`Self::set_retain_images`]. That copy already includes
    /// every queued update. Queued frees are kept.
    ///
    /// Textures without a copy are not queued. Their owners must send a whole image before
    /// sending partial updates or drawing them on the new painter.
    /// Returns how many textures were queued.
    pub fn request_full_reupload(&mut self) -> usize {
        self.delta.set.clear();
        #[expect(clippy::iter_over_hash_type)] // Order doesn't matter: one delta per id.
        for (id, image) in &self.images {
            if let Some(meta) = self.metas.get(id) {
                self.delta
                    .push(*id, ImageDelta::full(image.clone(), meta.options));
            }
        }
        self.delta.set.len()
    }

    /// Take and reset changes since last frame.
    ///
    /// These should be applied to the painting subsystem each frame.
    pub fn take_delta(&mut self) -> TexturesDelta {
        core::mem::take(&mut self.delta)
    }

    /// Get meta-data about a specific texture.
    pub fn meta(&self, id: TextureId) -> Option<&TextureMeta> {
        self.metas.get(&id)
    }

    /// Get meta-data about all allocated textures in some arbitrary order.
    pub fn allocated(&self) -> impl ExactSizeIterator<Item = (&TextureId, &TextureMeta)> {
        self.metas.iter()
    }

    /// Total number of allocated textures.
    pub fn num_allocated(&self) -> usize {
        self.metas.len()
    }
}

/// Writes `patch` into `image` at `pos`, as a painter applies a partial [`ImageDelta`].
fn apply_partial_delta(image: &mut ImageData, pos: [usize; 2], patch: &ImageData) {
    match (image, patch) {
        (ImageData::Color(image), ImageData::Color(patch)) => {
            let [x, y] = pos;
            let image_width = image.width();
            let patch_width = patch.width();
            if patch_width == 0 {
                return;
            }
            let pixels = alloc::sync::Arc::make_mut(image).pixels_mut();
            for (row, src) in patch.pixels().chunks_exact(patch_width).enumerate() {
                let dst = (y + row) * image_width + x;
                pixels[dst..dst + patch_width].copy_from_slice(src);
            }
        }
    }
}

impl Drop for TextureManager {
    fn drop(&mut self) {
        self.delta.clear(); // Prevent a debug panic on application shutdown
    }
}

/// Whether to keep a managed texture's CPU image for restoring it on a new painter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TextureRetention {
    /// Use the texture manager's setting (see [`TextureManager::set_retain_images`]).
    #[default]
    Default,
    /// Never retain a CPU image. After a device replacement, the owner must upload a
    /// whole image again before drawing the texture or sending partial updates.
    Recreate,
}

/// Meta-data about an allocated texture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextureMeta {
    /// A human-readable name useful for debugging.
    pub name: String,

    /// width x height
    pub resolution: [usize; 2],

    /// 4 or 1
    pub bytes_per_pixel: usize,

    /// Free when this reaches zero.
    pub retain_count: usize,

    /// The texture filtering mode to use when rendering.
    pub options: TextureOptions,

    /// Whether this texture participates in CPU image retention.
    pub retention: TextureRetention,
}

impl TextureMeta {
    /// Size in bytes.
    /// width x height x [`Self::bytes_per_pixel`].
    pub fn bytes_used(&self) -> usize {
        self.resolution[0] * self.resolution[1] * self.bytes_per_pixel
    }
}

// ----------------------------------------------------------------------------

/// How the texture texels are filtered.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub struct TextureOptions {
    /// How to filter when magnifying (when texels are larger than pixels).
    pub magnification: TextureFilter,

    /// How to filter when minifying (when texels are smaller than pixels).
    pub minification: TextureFilter,

    /// How to wrap the texture when the texture coordinates are outside the [0, 1] range.
    pub wrap_mode: TextureWrapMode,

    /// How to filter between texture mipmaps.
    ///
    /// Mipmaps ensures textures look smooth even when the texture is very small and pixels are much
    /// larger than individual texels.
    ///
    /// # Notes
    ///
    /// - This may not be available on all backends (currently only `egui_glow`).
    pub mipmap_mode: Option<TextureFilter>,
}

impl TextureOptions {
    /// Linear magnification and minification.
    pub const LINEAR: Self = Self {
        magnification: TextureFilter::Linear,
        minification: TextureFilter::Linear,
        wrap_mode: TextureWrapMode::ClampToEdge,
        mipmap_mode: None,
    };

    /// Nearest magnification and minification.
    pub const NEAREST: Self = Self {
        magnification: TextureFilter::Nearest,
        minification: TextureFilter::Nearest,
        wrap_mode: TextureWrapMode::ClampToEdge,
        mipmap_mode: None,
    };

    /// Linear magnification and minification, but with the texture repeated.
    pub const LINEAR_REPEAT: Self = Self {
        magnification: TextureFilter::Linear,
        minification: TextureFilter::Linear,
        wrap_mode: TextureWrapMode::Repeat,
        mipmap_mode: None,
    };

    /// Linear magnification and minification, but with the texture mirrored and repeated.
    pub const LINEAR_MIRRORED_REPEAT: Self = Self {
        magnification: TextureFilter::Linear,
        minification: TextureFilter::Linear,
        wrap_mode: TextureWrapMode::MirroredRepeat,
        mipmap_mode: None,
    };

    /// Nearest magnification and minification, but with the texture repeated.
    pub const NEAREST_REPEAT: Self = Self {
        magnification: TextureFilter::Nearest,
        minification: TextureFilter::Nearest,
        wrap_mode: TextureWrapMode::Repeat,
        mipmap_mode: None,
    };

    /// Nearest magnification and minification, but with the texture mirrored and repeated.
    pub const NEAREST_MIRRORED_REPEAT: Self = Self {
        magnification: TextureFilter::Nearest,
        minification: TextureFilter::Nearest,
        wrap_mode: TextureWrapMode::MirroredRepeat,
        mipmap_mode: None,
    };

    pub const fn with_mipmap_mode(self, mipmap_mode: Option<TextureFilter>) -> Self {
        Self {
            mipmap_mode,
            ..self
        }
    }
}

impl Default for TextureOptions {
    /// The default is linear for both magnification and minification.
    fn default() -> Self {
        Self::LINEAR
    }
}

/// How the texture texels are filtered.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum TextureFilter {
    /// Show the nearest pixel value.
    ///
    /// When zooming in you will get sharp, square pixels/texels.
    /// When zooming out you will get a very crisp (and aliased) look.
    Nearest,

    /// Linearly interpolate the nearest neighbors, creating a smoother look when zooming in and out.
    Linear,
}

/// Defines how textures are wrapped around objects when texture coordinates fall outside the [0, 1] range.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
pub enum TextureWrapMode {
    /// Stretches the edge pixels to fill beyond the texture's bounds.
    ///
    /// This is what you want to use for a normal image in a GUI.
    #[default]
    ClampToEdge,

    /// Tiles the texture across the surface, repeating it horizontally and vertically.
    Repeat,

    /// Mirrors the texture with each repetition, creating symmetrical tiling.
    MirroredRepeat,
}

// ----------------------------------------------------------------------------

/// What has been allocated and freed during the last period.
///
/// These are commands given to the integration painter.
#[derive(Clone, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize, serde::Serialize))]
#[must_use = "The painter must take care of this"]
pub struct TexturesDelta {
    /// New or changed textures. Apply before painting.
    pub set: HashMap<TextureId, SmallVec<[ImageDelta; 1]>>,

    /// Textures to free after painting.
    pub free: HashSet<TextureId>,
}

impl TexturesDelta {
    pub fn is_empty(&self) -> bool {
        self.set.is_empty() && self.free.is_empty()
    }

    /// Inserts a [`ImageDelta`].
    ///
    /// If this [`TexturesDelta`] already contains this [`TextureId`], and this is a `whole` delta,
    /// the previous deltas for this id are discarded.
    pub fn push(&mut self, id: TextureId, delta: ImageDelta) {
        if delta.is_whole() {
            // It replaces the whole texture, fine to overwrite any previous deltas
            self.set.insert(id, smallvec![delta]);
        } else {
            self.set.entry(id).or_default().push(delta);
        }
    }

    pub fn free(&mut self, id: TextureId) {
        self.free.insert(id);
    }

    #[expect(clippy::iter_over_hash_type)]
    pub fn append(&mut self, mut newer: Self) {
        // Only clear previous entries on append, not on set, since within a frame a texture might
        // be created and immediately removed again.
        for id in &newer.free {
            self.set.remove(id);
        }
        for (id, deltas) in newer.set.drain() {
            for delta in deltas {
                self.push(id, delta);
            }
        }
        self.free.extend(mem::take(&mut newer.free));
    }

    pub fn clear(&mut self) {
        self.set.clear();
        self.free.clear();
    }
}

impl Drop for TexturesDelta {
    fn drop(&mut self) {
        debug_assert!(
            self.is_empty(),
            "Dropped TexturesDelta with {} unapplied deltas. Deltas need to be handled. \
            If you want to drop this intentionally call `clear` before dropping.",
            self.free.len() + self.set.len()
        );
    }
}

impl core::fmt::Debug for TexturesDelta {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        use core::fmt::Write as _;

        let mut debug_struct = f.debug_struct("TexturesDelta");
        if !self.set.is_empty() {
            let mut string = String::new();
            #[expect(clippy::iter_over_hash_type)]
            for (tex_id, deltas) in &self.set {
                for delta in deltas {
                    let size = delta.image.resolution();
                    if let Some(pos) = delta.pos {
                        write!(
                            string,
                            "{:?} partial ([{} {}] - [{} {}]), ",
                            tex_id,
                            pos[0],
                            pos[1],
                            pos[0] + size[0],
                            pos[1] + size[1]
                        )
                        .ok();
                    } else {
                        write!(string, "{:?} full {}x{}, ", tex_id, size[0], size[1]).ok();
                    }
                }
            }
            debug_struct.field("set", &string);
        }
        if !self.free.is_empty() {
            debug_struct.field("free", &self.free);
        }
        debug_struct.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Color32, ColorImage};

    fn take(manager: &mut TextureManager) -> TexturesDelta {
        manager.take_delta()
    }

    /// The whole deltas of `delta`, by id. Clears it so its drop check passes.
    fn whole_images(mut delta: TexturesDelta) -> HashMap<TextureId, ColorImage> {
        let images = delta
            .set
            .iter()
            .map(|(id, deltas)| {
                assert_eq!(deltas.len(), 1, "{id:?} should have exactly one delta");
                assert!(deltas[0].is_whole(), "{id:?} should get a whole delta");
                let ImageData::Color(image) = &deltas[0].image;
                (*id, (**image).clone())
            })
            .collect();
        delta.clear();
        images
    }

    fn filled(size: [usize; 2], color: Color32) -> ColorImage {
        ColorImage::filled(size, color)
    }

    #[test]
    fn retention_is_off_by_default() {
        let mut manager = TextureManager::default();
        assert!(!manager.retains_images());
        let id = manager.alloc(
            "a".to_owned(),
            filled([2, 2], Color32::RED).into(),
            TextureOptions::NEAREST,
        );
        take(&mut manager).clear();

        assert!(manager.retained_image(id).is_none());
        assert_eq!(manager.request_full_reupload(), 0);
        assert!(take(&mut manager).is_empty());
    }

    #[test]
    fn retained_image_follows_alloc_whole_and_partial_sets() {
        let mut manager = TextureManager::default();
        manager.set_retain_images(true);
        let id = manager.alloc(
            "a".to_owned(),
            filled([3, 2], Color32::BLACK).into(),
            TextureOptions::NEAREST,
        );
        let ImageData::Color(retained) = manager.retained_image(id).unwrap();
        assert_eq!(**retained, filled([3, 2], Color32::BLACK));

        // A whole update replaces the copy, including its size.
        manager.set(
            id,
            ImageDelta::full(filled([4, 3], Color32::BLUE), TextureOptions::NEAREST),
        );
        // Two overlapping partial updates, applied in order.
        manager.set(
            id,
            ImageDelta::partial(
                [1, 1],
                filled([2, 2], Color32::RED),
                TextureOptions::NEAREST,
            ),
        );
        manager.set(
            id,
            ImageDelta::partial(
                [2, 0],
                filled([2, 2], Color32::GREEN),
                TextureOptions::NEAREST,
            ),
        );
        take(&mut manager).clear();

        let b = Color32::BLUE;
        let r = Color32::RED;
        let g = Color32::GREEN;
        #[rustfmt::skip]
        let expected = ColorImage::new([4, 3], vec![
            b, b, g, g,
            b, r, g, g,
            b, r, r, b,
        ]);
        let ImageData::Color(retained) = manager.retained_image(id).unwrap();
        assert_eq!(**retained, expected);
    }

    #[test]
    fn recreate_textures_keep_no_copy_and_drop_old_partials_at_reupload() {
        let mut manager = TextureManager::default();
        manager.set_retain_images(true);
        let image = || filled([2, 2], Color32::BLACK);
        let kept = manager.alloc("kept".to_owned(), image().into(), TextureOptions::LINEAR);
        let recreated = manager.alloc_with_retention(
            "recreated".to_owned(),
            image().into(),
            TextureOptions::LINEAR,
            TextureRetention::Recreate,
        );
        assert!(manager.retained_image(recreated).is_none());
        manager.set(recreated, ImageDelta::full(image(), TextureOptions::LINEAR));
        let patch = || {
            ImageDelta::partial(
                [1, 1],
                filled([1, 1], Color32::WHITE),
                TextureOptions::NEAREST,
            )
        };
        manager.set(recreated, patch());
        let mut live = take(&mut manager);
        assert!(live.set[&recreated][0].is_whole());
        assert_eq!(live.set[&recreated][1].pos, Some([1, 1]));
        live.clear();

        manager.set(kept, patch());
        manager.set(recreated, patch());
        assert!(manager.retained_image(recreated).is_none());
        assert_eq!(manager.request_full_reupload(), 1);
        let mut recovered = take(&mut manager);
        assert!(!recovered.set.contains_key(&recreated));
        let whole = &recovered.set[&kept][0];
        assert!(whole.is_whole());
        assert_eq!(whole.options, TextureOptions::NEAREST);
        let ImageData::Color(image) = &whole.image;
        assert_eq!(image.pixels()[3], Color32::WHITE);
        recovered.clear();
    }

    #[test]
    fn partial_update_does_not_change_the_image_it_was_given() {
        let mut manager = TextureManager::default();
        manager.set_retain_images(true);
        let original = alloc::sync::Arc::new(filled([2, 2], Color32::BLACK));
        let id = manager.alloc(
            "a".to_owned(),
            ImageData::Color(alloc::sync::Arc::clone(&original)),
            TextureOptions::NEAREST,
        );
        manager.set(
            id,
            ImageDelta::partial(
                [0, 0],
                filled([1, 1], Color32::WHITE),
                TextureOptions::NEAREST,
            ),
        );
        // The full delta queued by `alloc` must still upload the original pixels.
        let mut delta = take(&mut manager);
        let ImageData::Color(queued) = &delta.set[&id][0].image;
        assert_eq!(**queued, filled([2, 2], Color32::BLACK));
        assert_eq!(*original, filled([2, 2], Color32::BLACK));
        delta.clear();

        let ImageData::Color(retained) = manager.retained_image(id).unwrap();
        assert_eq!(retained.pixels()[0], Color32::WHITE);
    }

    #[test]
    fn full_reupload_has_one_whole_delta_per_live_texture() {
        let mut manager = TextureManager::default();
        manager.set_retain_images(true);
        // The font atlas is `TextureId::default()`, allocated first and then set as a whole.
        let font = manager.alloc(
            "font".to_owned(),
            filled([0, 0], Color32::TRANSPARENT).into(),
            TextureOptions::LINEAR,
        );
        assert_eq!(font, TextureId::default());
        manager.set(
            font,
            ImageDelta::full(filled([4, 4], Color32::WHITE), TextureOptions::LINEAR),
        );
        let kept = manager.alloc(
            "kept".to_owned(),
            filled([1, 1], Color32::RED).into(),
            TextureOptions::NEAREST,
        );
        let retained_twice = manager.alloc(
            "retained twice".to_owned(),
            filled([1, 1], Color32::GREEN).into(),
            TextureOptions::NEAREST,
        );
        let freed = manager.alloc(
            "freed".to_owned(),
            filled([1, 1], Color32::BLUE).into(),
            TextureOptions::NEAREST,
        );
        take(&mut manager).clear();

        manager.retain(retained_twice);
        manager.free(retained_twice);
        manager.free(freed);
        assert!(manager.retained_image(freed).is_none());

        // A partial font update waiting in the delta is folded into the whole re-upload.
        manager.set(
            font,
            ImageDelta::partial(
                [0, 0],
                filled([1, 1], Color32::BLACK),
                TextureOptions::LINEAR,
            ),
        );
        assert_eq!(manager.request_full_reupload(), 3);

        let mut delta = take(&mut manager);
        assert!(delta.free.contains(&freed), "queued frees are kept");
        delta.free.clear();
        let images = whole_images(delta);
        assert_eq!(images.len(), 3);
        assert_eq!(images[&font].resolution(), [4, 4]);
        assert_eq!(images[&font].pixels()[0], Color32::BLACK);
        assert_eq!(images[&font].pixels()[1], Color32::WHITE);
        assert_eq!(images[&kept], filled([1, 1], Color32::RED));
        assert_eq!(images[&retained_twice], filled([1, 1], Color32::GREEN));
    }

    #[test]
    fn full_reupload_keeps_the_texture_options() {
        let mut manager = TextureManager::default();
        manager.set_retain_images(true);
        let id = manager.alloc(
            "a".to_owned(),
            filled([1, 1], Color32::RED).into(),
            TextureOptions::NEAREST_REPEAT,
        );
        take(&mut manager).clear();
        manager.request_full_reupload();
        let mut delta = take(&mut manager);
        assert_eq!(delta.set[&id][0].options, TextureOptions::NEAREST_REPEAT);
        delta.clear();
    }

    #[test]
    fn turning_retention_off_drops_the_copies() {
        let mut manager = TextureManager::default();
        manager.set_retain_images(true);
        let id = manager.alloc(
            "a".to_owned(),
            filled([1, 1], Color32::RED).into(),
            TextureOptions::NEAREST,
        );
        take(&mut manager).clear();
        manager.set_retain_images(false);
        assert!(manager.retained_image(id).is_none());
        assert_eq!(manager.request_full_reupload(), 0);
    }

    /// The order a painter sees after a device loss: partial deltas that were never applied,
    /// then the whole re-upload. A whole delta must replace them, and later partials must
    /// follow it.
    #[test]
    fn reupload_appended_after_stale_partials_replaces_them() {
        let mut manager = TextureManager::default();
        manager.set_retain_images(true);
        let id = manager.alloc(
            "a".to_owned(),
            filled([2, 2], Color32::BLACK).into(),
            TextureOptions::NEAREST,
        );
        take(&mut manager).clear();

        // Deltas the painter could not apply while the device was lost.
        manager.set(
            id,
            ImageDelta::partial(
                [0, 0],
                filled([1, 1], Color32::RED),
                TextureOptions::NEAREST,
            ),
        );
        let mut pending = take(&mut manager);

        manager.request_full_reupload();
        manager.set(
            id,
            ImageDelta::partial(
                [1, 1],
                filled([1, 1], Color32::GREEN),
                TextureOptions::NEAREST,
            ),
        );
        pending.append(take(&mut manager));

        let deltas = &pending.set[&id];
        assert_eq!(deltas.len(), 2);
        assert!(deltas[0].is_whole());
        let ImageData::Color(whole) = &deltas[0].image;
        assert_eq!(
            whole.pixels()[0],
            Color32::RED,
            "the copy includes the stale partial"
        );
        assert_eq!(deltas[1].pos, Some([1, 1]));
        pending.clear();
    }
}
