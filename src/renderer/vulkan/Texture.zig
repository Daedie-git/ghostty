//! Wrapper for handling textures.
const Self = @This();

const std = @import("std");
const vk = @import("vulkan");
const Context = @import("Context.zig");
const ImagePool = @import("ImagePool.zig");
const MemoryPool = @import("MemoryPool.zig");

const log = std.log.scoped(.vulkan);

/// Options for initializing a texture.
pub const Options = struct {
    ctx: *Context,
    format: vk.Format,

    /// Whether the texture can be drawn to.
    render_target: bool = false,
};

ctx: *Context,
image: vk.Image,
view: vk.ImageView,
memory: MemoryPool.Allocation,

/// The width of this texture.
width: usize,
/// The height of this texture.
height: usize,

pub const Error = error{
    /// The texture is larger than the device supports.
    UnsupportedSize,

    /// A Vulkan API call failed.
    VulkanFailed,
};

/// Initialize a texture. The data is copied, and uploaded with the next
/// frame.
pub fn init(
    opts: Options,
    width: usize,
    height: usize,
    data: ?[]const u8,
) Error!Self {
    const ctx = opts.ctx;
    const max_size = ctx.device.max_image_size;
    if (width > max_size or height > max_size) {
        log.warn("texture is too large size={d}x{d} max={d}", .{ width, height, max_size });
        return error.UnsupportedSize;
    }

    return create(opts, width, height, data) catch |err| {
        log.warn("failed to create a texture err={}", .{err});
        return error.VulkanFailed;
    };
}

fn create(opts: Options, width: usize, height: usize, data: ?[]const u8) !Self {
    const ctx = opts.ctx;
    const vkd = ctx.device.vkd;
    try ctx.addResource();
    errdefer ctx.removeResource();

    const image = try vkd.createImage(&.{
        .image_type = .@"2d",
        .format = opts.format,
        .extent = .{ .width = @intCast(width), .height = @intCast(height), .depth = 1 },
        .mip_levels = 1,
        .array_layers = 1,
        .samples = .{ .@"1" = true },
        .tiling = .optimal,
        .usage = .{
            .sampled = true,
            .transfer_dst = true,
            .color_attachment = opts.render_target,
        },
        .sharing_mode = .exclusive,
        .initial_layout = .undefined,
    }, null);
    errdefer vkd.destroyImage(image, null);

    const memory = try ctx.device.memory_pool.allocTexture(image);
    errdefer ctx.device.memory_pool.free(memory);

    const view = try vkd.createImageView(&.{
        .image = image,
        .view_type = .@"2d",
        .format = opts.format,
        .components = .{ .r = .identity, .g = .identity, .b = .identity, .a = .identity },
        .subresource_range = ImagePool.color_range,
    }, null);
    errdefer vkd.destroyImageView(view, null);

    // A render pass transitions its own attachment, not the upload batch.
    if (!opts.render_target or data != null) try ctx.uploads.addTexture(image);
    errdefer ctx.uploads.removeTexture(image);
    const self: Self = .{
        .ctx = ctx,
        .image = image,
        .view = view,
        .memory = memory,
        .width = width,
        .height = height,
    };
    if (data) |v| try self.write(0, 0, width, height, v);
    return self;
}

/// This can be called while a frame that uses the texture is being drawn.
pub fn deinit(self: Self) void {
    self.ctx.uploads.removeTexture(self.image);
    self.ctx.retire(.{ .texture = .{
        .image = self.image,
        .view = self.view,
        .memory = self.memory,
    } });
}

/// Replace a region of the texture with the provided data. This is uploaded
/// with the next frame and doesn't affect earlier ones.
///
/// Does NOT check the dimensions of the data to ensure correctness.
pub fn replaceRegion(
    self: Self,
    x: usize,
    y: usize,
    width: usize,
    height: usize,
    data: []const u8,
) Error!void {
    self.write(x, y, width, height, data) catch |err| {
        log.warn("failed to update a texture err={}", .{err});
        return error.VulkanFailed;
    };
}

fn write(
    self: Self,
    x: usize,
    y: usize,
    width: usize,
    height: usize,
    data: []const u8,
) !void {
    try self.ctx.uploads.write(self.image, .{
        .offset = .{ .x = @intCast(x), .y = @intCast(y) },
        .extent = .{ .width = @intCast(width), .height = @intCast(height) },
    }, data);
}
