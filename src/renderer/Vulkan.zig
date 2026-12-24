//! Graphics API wrapper for Vulkan.
pub const Vulkan = @This();

const std = @import("std");
const Allocator = std.mem.Allocator;
const vk = @import("vulkan");
const shadertoy = @import("shadertoy.zig");
const font = @import("../font/main.zig");
const configpkg = @import("../config.zig");
const rendererpkg = @import("../renderer.zig");
const Renderer = rendererpkg.GenericRenderer(Vulkan);
const Context = @import("vulkan/Context.zig");
pub const Device = @import("vulkan/Device.zig");

pub const GraphicsAPI = Vulkan;
pub const ExportedFrame = @import("exported_frame.zig").ExportedFrame;
pub const Target = @import("vulkan/Target.zig");
pub const Frame = @import("vulkan/Frame.zig");
pub const RenderPass = @import("vulkan/RenderPass.zig");
pub const Pipeline = @import("vulkan/Pipeline.zig");
const bufferpkg = @import("vulkan/buffer.zig");
pub const Buffer = bufferpkg.Buffer;
pub const Sampler = @import("vulkan/Sampler.zig");
pub const Texture = @import("vulkan/Texture.zig");
pub const shaders = @import("vulkan/shaders.zig");

pub const custom_shader_target: shadertoy.Target = .spirv;
// The fragCoord for Vulkan shaders is +Y = down.
pub const custom_shader_y_is_down = true;

/// This doesn't have to include the frames that the apprt is using, because
/// those don't keep anything but their image.
pub const swap_chain_count = Context.frame_count;

const log = std.log.scoped(.vulkan);

/// The shared render device.
device: *Device,

/// Our own state, which must not be copied.
ctx: *Context,

/// Alpha blending mode
blending: configpkg.Config.AlphaBlending,

/// The size of the surface in pixels.
width: u32,
height: u32,

pub fn init(
    alloc: Allocator,
    device: *Device,
    opts: rendererpkg.Options,
) !Vulkan {
    var self: Vulkan = .{
        .device = device,
        .ctx = try .create(alloc, device, &opts.thread.wakeup),
        .blending = opts.config.blending,
        .width = undefined,
        .height = undefined,
    };
    self.setViewport(opts.size.screen.width, opts.size.screen.height);
    return self;
}

pub fn deinit(self: *Vulkan) void {
    self.ctx.destroy();
    self.* = undefined;
}

/// Get the current size of the runtime surface.
pub fn surfaceSize(self: *const Vulkan) !struct { width: u32, height: u32 } {
    return .{ .width = self.width, .height = self.height };
}

/// Set the size of the surface in pixels. This is clamped to the largest
/// image that we can draw to.
pub fn setViewport(self: *Vulkan, width: u32, height: u32) void {
    self.width = @min(width, self.device.max_image_size);
    self.height = @min(height, self.device.max_image_size);
}

/// Actions taken before doing anything in `drawFrame`.
///
/// Right now there's nothing we need to do for Vulkan.
pub fn drawFrameStart(self: *Vulkan) void {
    _ = self;
}

/// Actions taken after `drawFrame` is done.
///
/// Right now there's nothing we need to do for Vulkan.
pub fn drawFrameEnd(self: *Vulkan) void {
    _ = self;
}

/// Find an image for the next frame to be drawn to. If this returns `busy`,
/// the apprt is using all of them, and the render thread is woken up when it
/// releases one.
pub fn reserveFrame(
    self: *Vulkan,
    renderer: *Renderer,
    width: u32,
    height: u32,
) Context.Reservation {
    return self.ctx.reserve(width, height, renderer.presentationHealth() == .healthy);
}

/// Release what's only needed while the surface is visible. All frames have
/// completed when this is called.
pub fn releaseFrameResources(self: *Vulkan) void {
    self.ctx.releaseFrameResources();
}

pub fn initShaders(
    self: *const Vulkan,
    alloc: Allocator,
    custom_shaders: []const []const u32,
) !shaders.Shaders {
    _ = alloc;
    if (custom_shaders.len > 0) log.warn("custom shaders aren't supported yet", .{});
    return .{ .pipelines = try self.device.builtinPipelines(self.targetFormat()) };
}

/// Initialize a new render target which can be presented by this API.
pub fn initTarget(self: *const Vulkan, width: usize, height: usize) !Target {
    return .init(.{
        .width = width,
        .height = height,
        .format = self.targetFormat(),
    });
}

/// Using an `*_srgb` format makes the GPU gamma encode the pixels written to
/// it *after* blending, which means we get linear alpha blending rather than
/// gamma-incorrect blending.
fn targetFormat(self: *const Vulkan) vk.Format {
    return if (self.blending.isLinear()) .r8g8b8a8_srgb else .r8g8b8a8_unorm;
}

/// Returns the options to use when constructing uniform buffers.
pub inline fn uniformBufferOptions(self: Vulkan) bufferpkg.Options {
    return .{ .device = self.device, .usage = .{ .uniform_buffer = true } };
}

/// Returns the options to use when constructing vertex buffers.
pub inline fn fgBufferOptions(self: Vulkan) bufferpkg.Options {
    return .{ .device = self.device, .usage = .{ .vertex_buffer = true } };
}

pub const imageBufferOptions = fgBufferOptions;
pub const bgImageBufferOptions = fgBufferOptions;

/// Returns the options to use when constructing storage buffers.
pub inline fn bgBufferOptions(self: Vulkan) bufferpkg.Options {
    return .{ .device = self.device, .usage = .{ .storage_buffer = true } };
}

/// Returns the options to use when constructing textures.
pub inline fn textureOptions(_: Vulkan) Texture.Options {
    return .{};
}

/// Returns the options to use when constructing samplers.
pub inline fn samplerOptions(_: Vulkan) Sampler.Options {
    return .{};
}

/// Pixel format for image texture options.
pub const ImageTextureFormat = enum {
    /// 1 byte per pixel grayscale.
    gray,
    /// 4 bytes per pixel RGBA.
    rgba,
    /// 4 bytes per pixel BGRA.
    bgra,
};

/// Returns the options to use when constructing textures for images.
pub inline fn imageTextureOptions(_: Vulkan, _: ImageTextureFormat, _: bool) Texture.Options {
    return .{};
}

/// Initializes a Texture suitable for the provided font atlas.
pub fn initAtlasTexture(_: *const Vulkan, atlas: *const font.Atlas) Texture.Error!Texture {
    return try .init(.{}, atlas.size, atlas.size, null);
}

/// Begin a frame.
pub inline fn beginFrame(
    self: *const Vulkan,
    /// Once the frame has been completed, the `frameCompleted` method
    /// on the renderer is called with the health status of the frame.
    renderer: *Renderer,
    /// The target is presented via the provided renderer's API when completed.
    target: *Target,
) !Frame {
    return try Frame.begin(.{ .ctx = self.ctx }, renderer, target);
}

test {
    _ = Device;
    _ = Context;
    _ = @import("vulkan/MemoryPool.zig");
    _ = shaders;
    _ = @import("vulkan/test.zig");
}
