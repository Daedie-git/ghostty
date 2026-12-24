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
const MemoryPool = @import("vulkan/MemoryPool.zig");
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

/// Textures only need the draw mutex, because nothing here belongs to a thread.
/// Their data is uploaded with the next frame. See `Uploads`.
pub const uploads_outside_draw = true;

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

/// Make the render thread update and draw. Can be called from any thread.
///
/// Having this also means that new images are only prepared once the apprt has
/// taken the frame with the last ones. We never block on the GPU like OpenGL
/// does, so without that nothing would limit how often we do it.
pub fn wakeRenderer(self: *const Vulkan) void {
    self.ctx.wake();
}

/// Actions taken before doing anything in `drawFrame`.
pub fn drawFrameStart(self: *Vulkan) void {
    self.ctx.incomplete = false;

    // The frame may need this memory.
    self.ctx.collect();
    self.device.memory_pool.trim(MemoryPool.max_spare_age);
}

/// Called when an image that should be visible is left out of the frame.
pub fn placementSkipped(self: *Vulkan) void {
    self.ctx.incomplete = true;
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
    return .init(alloc, self.ctx, self.targetFormat(), custom_shaders);
}

pub fn maxTextureSize(self: *const Vulkan) u32 {
    return self.device.max_image_size;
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

/// Returns the options to use when constructing buffers.
pub inline fn bufferOptions(self: Vulkan) bufferpkg.Options {
    return .{ .ctx = self.ctx };
}

pub const uniformBufferOptions = bufferOptions;
pub const fgBufferOptions = bufferOptions;
pub const bgBufferOptions = bufferOptions;
pub const imageBufferOptions = bufferOptions;
pub const bgImageBufferOptions = bufferOptions;

/// Returns the options to use when constructing textures.
pub inline fn textureOptions(self: Vulkan) Texture.Options {
    return .{
        .ctx = self.ctx,
        .format = self.targetFormat(),
        // textureOptions is currently only used for custom shaders, which
        // draw to these textures too.
        .render_target = true,
    };
}

/// Returns the options to use when constructing samplers.
pub inline fn samplerOptions(self: Vulkan) Sampler.Options {
    return .{
        .device = self.device,
        // These parameters match Shadertoy behaviors.
        .min_filter = .linear,
        .mag_filter = .linear,
        .address_mode_u = .clamp_to_edge,
        .address_mode_v = .clamp_to_edge,
    };
}

/// Pixel format for image texture options.
pub const ImageTextureFormat = enum {
    /// 4 bytes per pixel RGBA. The generic renderer converts all images to
    /// this.
    rgba,
};

/// Returns the options to use when constructing textures for images.
pub inline fn imageTextureOptions(
    self: Vulkan,
    format: ImageTextureFormat,
    srgb: bool,
) Texture.Options {
    return .{
        .ctx = self.ctx,
        .format = switch (format) {
            .rgba => if (srgb) .r8g8b8a8_srgb else .r8g8b8a8_unorm,
        },
    };
}

/// Initializes a Texture suitable for the provided font atlas.
pub fn initAtlasTexture(self: *const Vulkan, atlas: *const font.Atlas) Texture.Error!Texture {
    return try .init(.{
        .ctx = self.ctx,
        .format = switch (atlas.format) {
            .grayscale => .r8_unorm,
            // `src/font/face/freetype.zig` renders sRGB with premultiplied
            // alpha. An sRGB format can't decode that because it expects
            // straight alpha, so the shader does it.
            .bgra => .b8g8r8a8_unorm,
            else => @panic("unsupported atlas format for Vulkan texture"),
        },
    }, atlas.size, atlas.size, null);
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
    _ = MemoryPool;
    _ = @import("vulkan/Uploads.zig");
    _ = @import("vulkan/covered_images_test.zig");
    _ = shaders;
    _ = @import("vulkan/test.zig");
}

test "cells for another font grid aren't drawn" {
    const testing = std.testing;
    const fake = @import("vulkan/fake.zig");
    var driver: fake.Driver = undefined;
    try driver.init();
    const ctx: *Context = try .create(testing.allocator, &driver.device, null);

    var r: Renderer = undefined;
    r.draw_mutex = .init;
    r.api = .{
        .device = &driver.device,
        .ctx = ctx,
        .blending = .native,
        .width = 1,
        .height = 1,
    };
    r.scrollbar_dirty = false;
    r.display_realized = true;
    r.swap_chain = null;
    r.cells_rebuilt = false;
    r.images_rebuilt = true;

    // Not even if someone waits for the frame, like after a resize.
    r.cells_outdated = true;
    const objects = fake.liveObjects();
    try r.drawFrame(true);
    try testing.expect(r.swap_chain == null);
    try testing.expectEqual(objects, fake.liveObjects());

    // What changed is still there for the next draw.
    try testing.expect(r.images_rebuilt);

    ctx.destroy();
    try driver.deinit();
}
