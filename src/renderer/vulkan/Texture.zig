//! Wrapper for handling textures.
//!
//! Textures aren't implemented yet, so this only has a size. That is enough
//! for the generic renderer to run. A frame that needs a texture fails, see
//! `RenderPass`.
const Self = @This();

/// Options for initializing a texture.
pub const Options = struct {};

/// The width of this texture.
width: usize,
/// The height of this texture.
height: usize,

pub const Error = error{
    /// The texture has data, which we can't upload.
    Unimplemented,
};

/// Initialize a texture
pub fn init(
    _: Options,
    width: usize,
    height: usize,
    data: ?[]const u8,
) Error!Self {
    if (data != null) return error.Unimplemented;
    return .{ .width = width, .height = height };
}

pub fn deinit(_: Self) void {}

/// This is only used for the font atlas. It has to succeed because the atlas
/// is synced for every frame, including those without any text.
pub fn replaceRegion(
    _: Self,
    _: usize,
    _: usize,
    _: usize,
    _: usize,
    _: []const u8,
) Error!void {}
