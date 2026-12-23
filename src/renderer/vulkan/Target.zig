//! Represents a render target.
//!
//! This doesn't have an image. An image can be in use long after the frame
//! that drew it completes, so every frame gets whichever one is free from the
//! surface's `ImagePool`. The target only says what the image must be like.
const Self = @This();

const vk = @import("vulkan");

/// Options for initializing a Target
pub const Options = struct {
    /// Desired width
    width: usize,
    /// Desired height
    height: usize,

    /// The format to draw with, one of `Device.target_formats`.
    format: vk.Format,
};

/// Current width of this target.
width: usize,
/// Current height of this target.
height: usize,

format: vk.Format,

pub fn init(opts: Options) Self {
    return .{
        .width = opts.width,
        .height = opts.height,
        .format = opts.format,
    };
}

pub fn deinit(self: *Self) void {
    _ = self;
}
