//! Represents a render target.
//!
//! The presented image comes from `ImagePool` and can outlive the frame.
//! Only a private intermediate for alpha conversion belongs to this target.
const Self = @This();

const vk = @import("vulkan");
const Texture = @import("Texture.zig");
const Context = @import("Context.zig");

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
/// The frame owns the texture and borrows the pipeline from the device.
resolve: ?struct {
    texture: Texture,
    pipeline: @import("Pipeline.zig"),
} = null,

pub fn init(opts: Options) Self {
    return .{
        .width = opts.width,
        .height = opts.height,
        .format = opts.format,
    };
}

pub fn setResolve(self: *Self, ctx: *Context, needed: bool) !void {
    if (needed == (self.resolve != null)) return;
    if (needed) {
        const pipeline = try ctx.device.alphaPipeline();
        const texture = try Texture.init(.{
            .ctx = ctx,
            .format = self.format,
            .render_target = true,
        }, self.width, self.height, null);
        self.resolve = .{ .pipeline = pipeline, .texture = texture };
    } else {
        self.resolve.?.texture.deinit();
        self.resolve = null;
    }
}

pub fn deinit(self: *Self) void {
    if (self.resolve) |r| r.texture.deinit();
}

test "a failed resolve texture allocation leaves the target reusable" {
    const testing = @import("std").testing;
    const fake = @import("fake.zig");
    var driver: fake.Driver = undefined;
    try driver.init();
    errdefer driver.abort();
    const ctx: *Context = try .create(testing.allocator, &driver.device, null);
    var target = init(.{ .width = 10, .height = 10, .format = .r8g8b8a8_srgb });

    // Fail the texture allocation, not the shared pipeline creation.
    _ = try driver.device.alphaPipeline();
    fake.fail_after = 0;
    defer fake.fail_after = null;
    try testing.expectError(error.VulkanFailed, target.setResolve(ctx, true));
    try testing.expect(target.resolve == null);
    fake.fail_after = null;
    try target.setResolve(ctx, true);
    try testing.expect(target.resolve != null);
    target.deinit();
    ctx.destroy();
    try driver.deinit();
}
