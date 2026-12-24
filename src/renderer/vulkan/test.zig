//! Tests that draw with a real device. They are skipped if there is none.
const std = @import("std");
const builtin = @import("builtin");
const testing = std.testing;
const vk = @import("vulkan");
const math = @import("../../math.zig");
const terminal = @import("../../terminal/main.zig");
const imagepkg = @import("../image.zig");
const Vulkan = @import("../Vulkan.zig");
const Buffer = @import("buffer.zig").Buffer;
const MappedBuffer = @import("buffer.zig").MappedBuffer;
const Context = @import("Context.zig");
const Device = @import("Device.zig");
const Dmabuf = @import("../Dmabuf.zig");
const ExportedFrame = @import("../exported_frame.zig").ExportedFrame;
const ImagePool = @import("ImagePool.zig");
const Pipeline = @import("Pipeline.zig");
const RenderPass = @import("RenderPass.zig");
const Target = @import("Target.zig");
const Texture = @import("Texture.zig");
const shaders = @import("shaders.zig");
const shadertoy = @import("../shadertoy.zig");

const width = 67;
const height = 45;
const cell_size = 16;
const columns = 4;
const rows = 2;

/// Opaque, except for the last one, which shows the background of the window.
const cells = [rows * columns]shaders.CellBg{
    .{ 255, 0, 0, 255 },   .{ 0, 255, 0, 255 },  .{ 0, 0, 255, 255 },    .{ 255, 255, 0, 255 },
    .{ 0, 255, 255, 255 }, .{ 12, 34, 56, 255 }, .{ 200, 100, 50, 255 }, .{ 0, 0, 0, 0 },
};
const bg_color: [4]u8 = .{ 10, 20, 30, 255 };

fn expectedPixel(x: usize, y: usize) [4]u8 {
    const column = x / cell_size;
    const row = y / cell_size;
    if (column >= columns or row >= rows) return bg_color;
    const color = cells[row * columns + column];
    return if (color[3] == 0) bg_color else color;
}

fn initDevice(consumer: ?Device.Options.Consumer) !*Device {
    // An explicitly selected driver (e.g. lavapipe in CI) must run the tests,
    // with validation if that's part of this build.
    const required = testing.environ.containsConstant("VK_DRIVER_FILES");
    const device = Device.init(testing.allocator, .{ .consumer = consumer }) catch |err| {
        if (required) return err;
        return switch (err) {
            error.NoDevice, error.IncompatibleDriver, error.VulkanOutdated => error.SkipZigTest,
            else => err,
        };
    };
    errdefer device.deinit(testing.allocator);
    if (required and builtin.mode == .debug and device.messenger == .null) {
        return error.ValidationUnavailable;
    }
    return device;
}

/// Accepts a single modifier, or any if it's null.
const TestConsumer = struct {
    modifier: ?u64 = null,

    fn consumer(self: *TestConsumer) Device.Options.Consumer {
        return .{ .context = self, .supports = &supports };
    }

    fn supports(context: *anyopaque, _: u32, modifier: u64) bool {
        const self: *TestConsumer = @ptrCast(@alignCast(context));
        return self.modifier == null or self.modifier == modifier;
    }
};

const Presenter = struct {
    frame: ?ExportedFrame = null,

    fn completed(submission: *Device.Submission, result: Device.Submission.Result) void {
        const recording: *Context.Recording = .fromSubmission(submission);
        const self: *Presenter = @ptrCast(@alignCast(recording.userdata));
        self.frame = recording.finish(result);
        recording.presented.set(testing.io);
    }
};

/// Draws the cell backgrounds.
const Cells = struct {
    fn draw(_: Cells, pass: *RenderPass, frame: *const FrameData) void {
        for ([_]Pipeline{ frame.pipelines.bg_color, frame.pipelines.cell_bg }) |pipeline| {
            pass.step(.{
                .pipeline = pipeline,
                .uniforms = frame.uniforms.buffer,
                .buffers = &.{ null, frame.bg_cells.buffer },
                .draw = .{ .type = .triangle, .vertex_count = 3 },
            });
        }
    }
};

/// What everything that is drawn can use.
const FrameData = struct {
    pipelines: shaders.PipelineCollection,
    uniforms: Buffer(shaders.Uniforms),
    bg_cells: Buffer(shaders.CellBg),
};

/// Draw a frame, with a `draw` function like the one of `Cells`. The caller
/// owns the frame.
fn draw(ctx: *Context, format: vk.Format, dmabuf: bool, scene: anytype) !ExportedFrame {
    return drawWithUniforms(ctx, format, dmabuf, scene, defaultUniforms(format));
}

fn defaultUniforms(format: vk.Format) shaders.Uniforms {
    return .{
        .projection_matrix = @bitCast(math.ortho2d(0, width, height, 0)),
        .screen_size = .{ width, height },
        .cell_size = .{ cell_size, cell_size },
        .grid_size = .{ columns, rows },
        .grid_padding = @splat(0),
        .padding_extend = .{},
        .min_contrast = 1,
        .cursor_pos = @splat(std.math.maxInt(u16)),
        .cursor_color = @splat(0),
        .bg_color = bg_color,
        .bools = .{
            .cursor_wide = false,
            .use_display_p3 = false,
            .use_linear_blending = format == .r8g8b8a8_srgb,
        },
    };
}

fn drawWithUniforms(
    ctx: *Context,
    format: vk.Format,
    dmabuf: bool,
    scene: anytype,
    values: shaders.Uniforms,
) !ExportedFrame {
    const uniforms: Buffer(shaders.Uniforms) = try .initFill(.{ .ctx = ctx }, &.{values});
    defer uniforms.deinit();
    const bg_cells: Buffer(shaders.CellBg) = try .initFill(.{ .ctx = ctx }, &cells);
    defer bg_cells.deinit();
    const frame: FrameData = .{
        .pipelines = try ctx.device.builtinPipelines(format),
        .uniforms = uniforms,
        .bg_cells = bg_cells,
    };

    var target: Target = .init(.{
        .width = width,
        .height = height,
        .format = format,
    });
    defer target.deinit();
    try target.setResolve(ctx, format == .r8g8b8a8_srgb and values.bg_color[3] != 255);

    try testing.expectEqual(.ready, ctx.reserve(width, height, dmabuf));
    const recording = try ctx.begin(width, height);
    var pass: RenderPass = .begin(.{
        .recording = recording,
        .attachments = &.{.{
            .target = .{ .target = target },
            .clear_color = @splat(0),
        }},
    });
    scene.draw(&pass, &frame);
    pass.complete();
    if (target.resolve) |r| RenderPass.resolve(recording, r.texture, r.pipeline);

    return present(recording);
}

fn present(recording: *Context.Recording) !ExportedFrame {
    // The callback is called in any case, and uses the presenter.
    var presenter: Presenter = .{};
    const submitted = recording.submit(&presenter, &Presenter.completed);
    recording.presented.waitUncancelable(testing.io);
    try testing.expect(submitted);
    return presenter.frame orelse error.TestUnexpectedResult;
}

const Copy = struct {
    submission: Device.Submission = .{ .callback = &completed },
    result: Device.Submission.Result = undefined,
    done: std.Io.Event = .unset,

    fn completed(submission: *Device.Submission, result: Device.Submission.Result) void {
        const self: *Copy = @fieldParentPtr("submission", submission);
        self.result = result;
        self.done.set(testing.io);
    }
};

/// Whether `readDmabuf` can import images with this modifier. Exporting an
/// image that is drawn to doesn't imply that.
fn canRead(device: *Device, modifier: u64) !bool {
    const supported = try Device.formatModifiers(
        testing.allocator,
        device.vki,
        device.physical_device,
        .r8g8b8a8_unorm,
    );
    defer testing.allocator.free(supported);
    for (supported) |v| {
        if (v.drm_format_modifier != modifier) continue;
        if (!v.drm_format_modifier_tiling_features.transfer_src) return false;
        break;
    } else return false;

    var external: vk.ExternalImageFormatProperties = .{
        .external_memory_properties = .{
            .external_memory_features = .{},
            .compatible_handle_types = .{},
        },
    };
    var props: vk.ImageFormatProperties2 = .{
        .p_next = &external,
        .image_format_properties = undefined,
    };
    const handle: vk.PhysicalDeviceExternalImageFormatInfo = .{
        .handle_type = .{ .dma_buf_ext = true },
    };
    device.vki.getPhysicalDeviceImageFormatProperties2(device.physical_device, &.{
        .p_next = &vk.PhysicalDeviceImageDrmFormatModifierInfoEXT{
            .p_next = &handle,
            .drm_format_modifier = modifier,
            .sharing_mode = .exclusive,
        },
        .format = .r8g8b8a8_unorm,
        .type = .@"2d",
        .tiling = .drm_format_modifier_ext,
        .usage = .{ .transfer_src = true },
    }, &props) catch |err| switch (err) {
        error.FormatNotSupported => return false,
        else => return err,
    };
    return external.external_memory_properties.external_memory_features.importable;
}

/// The validation layers get the features of modifiers from a newer list than
/// we do. Lavapipe doesn't fill that in, so they report that nothing can be
/// done with an image that has a modifier.
fn canValidateModifiers(device: *Device) bool {
    if (device.messenger == .null) return true;
    var list: vk.DrmFormatModifierPropertiesList2EXT = .{};
    var props: vk.FormatProperties2 = .{ .p_next = &list, .format_properties = undefined };
    device.vki.getPhysicalDeviceFormatProperties2(
        device.physical_device,
        .r8g8b8a8_unorm,
        &props,
    );
    return list.drm_format_modifier_count > 0;
}

/// Import a frame like a compositor would, and copy its pixels.
fn readDmabuf(device: *Device, dmabuf: Dmabuf, pixels: []u8) !void {
    const vkd = device.vkd;
    var layouts: [Dmabuf.max_planes]vk.SubresourceLayout = undefined;
    for (0..dmabuf.planes.count) |i| layouts[i] = .{
        .offset = @intCast(dmabuf.planes.offsets[i]),
        .size = 0,
        .row_pitch = @intCast(dmabuf.planes.strides[i]),
        .array_pitch = 0,
        .depth_pitch = 0,
    };
    const external: vk.ExternalMemoryImageCreateInfo = .{
        .handle_types = .{ .dma_buf_ext = true },
    };
    const image = try vkd.createImage(&.{
        .p_next = &vk.ImageDrmFormatModifierExplicitCreateInfoEXT{
            .p_next = &external,
            .drm_format_modifier = dmabuf.modifier,
            .drm_format_modifier_plane_count = @intCast(dmabuf.planes.count),
            .p_plane_layouts = &layouts,
        },
        .image_type = .@"2d",
        .format = .r8g8b8a8_unorm,
        .extent = .{ .width = dmabuf.width, .height = dmabuf.height, .depth = 1 },
        .mip_levels = 1,
        .array_layers = 1,
        .samples = .{ .@"1" = true },
        .tiling = .drm_format_modifier_ext,
        .usage = .{ .transfer_src = true },
        .sharing_mode = .exclusive,
        .initial_layout = .undefined,
    }, null);
    defer vkd.destroyImage(image, null);

    // The import takes the fd, but only if it succeeds.
    const fd: c_int = @intCast(std.posix.system.fcntl(
        dmabuf.planes.fds[0],
        std.posix.F.DUPFD_CLOEXEC,
        @as(c_int, 0),
    ));
    try testing.expect(fd >= 0);
    var requirements = vkd.getImageMemoryRequirements(image);
    const memory = memory: {
        errdefer _ = std.posix.system.close(fd);
        var fd_props: vk.MemoryFdPropertiesKHR = .{ .memory_type_bits = 0 };
        try vkd.getMemoryFdPropertiesKHR(.{ .dma_buf_ext = true }, fd, &fd_props);
        requirements.memory_type_bits &= fd_props.memory_type_bits;
        const dedicated: vk.MemoryDedicatedAllocateInfo = .{ .image = image };
        break :memory try device.allocate(requirements, .{}, .{}, &vk.ImportMemoryFdInfoKHR{
            .p_next = &dedicated,
            .handle_type = .{ .dma_buf_ext = true },
            .fd = fd,
        });
    };
    defer vkd.freeMemory(memory, null);
    try vkd.bindImageMemory(image, memory, 0);

    const buffer: MappedBuffer = try .init(
        .{ .device = device, .usage = .{ .transfer_dst = true } },
        pixels.len,
        .{ .host_coherent = true },
        .{},
    );
    defer buffer.deinit(vkd);

    const pool = try vkd.createCommandPool(&.{
        .queue_family_index = device.queue_family,
    }, null);
    defer vkd.destroyCommandPool(pool, null);
    var handle: [1]vk.CommandBuffer = undefined;
    try vkd.allocateCommandBuffers(&.{
        .command_pool = pool,
        .level = .primary,
        .command_buffer_count = 1,
    }, &handle);
    const cmd: vk.CommandBufferProxy = .init(handle[0], vkd.wrapper);

    try cmd.beginCommandBuffer(&.{ .flags = .{ .one_time_submit = true } });
    cmd.pipelineBarrier2(&.{
        .image_memory_barrier_count = 1,
        .p_image_memory_barriers = &.{.{
            .dst_stage_mask = .{ .copy = true },
            .dst_access_mask = .{ .transfer_read = true },
            .old_layout = .general,
            .new_layout = .transfer_src_optimal,
            .src_queue_family_index = vk.QUEUE_FAMILY_FOREIGN_EXT,
            .dst_queue_family_index = device.queue_family,
            .image = image,
            .subresource_range = ImagePool.color_range,
        }},
    });
    cmd.copyImageToBuffer(image, .transfer_src_optimal, buffer.buffer, &.{.{
        .buffer_offset = 0,
        .buffer_row_length = 0,
        .buffer_image_height = 0,
        .image_subresource = .{
            .aspect_mask = .{ .color = true },
            .mip_level = 0,
            .base_array_layer = 0,
            .layer_count = 1,
        },
        .image_offset = .{ .x = 0, .y = 0, .z = 0 },
        .image_extent = .{ .width = dmabuf.width, .height = dmabuf.height, .depth = 1 },
    }});
    cmd.pipelineBarrier2(&.{
        .memory_barrier_count = 1,
        .p_memory_barriers = &.{.{
            .src_stage_mask = .{ .copy = true },
            .src_access_mask = .{ .transfer_write = true },
            .dst_stage_mask = .{ .host = true },
            .dst_access_mask = .{ .host_read = true },
        }},
    });
    try cmd.endCommandBuffer();

    // The callback is called in any case, and uses the copy.
    var copy: Copy = .{};
    const submitted = device.submit(&copy.submission, cmd.handle);
    copy.done.waitUncancelable(testing.io);
    try testing.expect(submitted);
    try testing.expectEqual(.complete, copy.result);
    @memcpy(pixels, buffer.data);
}

fn expectPixels(pixels: []const u8) !void {
    for (0..height) |y| for (0..width) |x| {
        const actual = pixels[(y * width + x) * 4 ..][0..4];
        for (expectedPixel(x, y), actual) |e, a| {
            // Going through linear space can round differently.
            if (@max(e, a) - @min(e, a) > 1) {
                std.debug.print("pixel {d},{d}: expected {any}, found {any}\n", .{
                    x, y, expectedPixel(x, y), actual,
                });
                return error.TestUnexpectedResult;
            }
        }
    };
}

/// Run a test that also fails if validation finds an error, which includes
/// what it finds when the test destroys its device.
fn expectValid(comptime func: fn () anyerror!void) !void {
    const before = Device.validation_errors.load(.monotonic);
    try func();
    try testing.expectEqual(before, Device.validation_errors.load(.monotonic));
}

test "exported frames have the right pixels" {
    // The test runner's summary doesn't name skipped tests. Make it clear
    // whether an explicitly selected driver exercised the DMA-BUF path.
    const report = testing.environ.containsConstant("VK_DRIVER_FILES");
    expectValid(testExport) catch |err| {
        if (report and err == error.SkipZigTest) std.debug.print("DMA-BUF export: skipped\n", .{});
        return err;
    };
    if (report) std.debug.print("DMA-BUF export: passed\n", .{});
}

fn testExport() !void {
    // Find out what the driver supports, then try each modifier by itself.
    const modifiers = modifiers: {
        var any: TestConsumer = .{};
        const device = try initDevice(any.consumer());
        defer device.deinit(testing.allocator);
        if (!canValidateModifiers(device)) return error.SkipZigTest;
        break :modifiers try testing.allocator.dupe(Device.Modifier, device.modifiers);
    };
    defer testing.allocator.free(modifiers);

    var tested: usize = 0;
    for (modifiers) |modifier| {
        var only: TestConsumer = .{ .modifier = modifier.modifier };
        const device = try initDevice(only.consumer());
        defer device.deinit(testing.allocator);
        const importer = try initDevice(only.consumer());
        defer importer.deinit(testing.allocator);
        if (!try canRead(importer, modifier.modifier)) continue;
        tested += 1;

        const ctx: *Context = try .create(testing.allocator, device, null);
        defer ctx.destroy();

        for (Device.target_formats) |format| {
            const frame = try draw(ctx, format, true, Cells{});
            defer frame.deinit();
            try testing.expectEqual(modifier.modifier, frame.dmabuf.modifier);

            const pixels = try testing.allocator.alloc(u8, width * height * 4);
            defer testing.allocator.free(pixels);
            try readDmabuf(importer, frame.dmabuf, pixels);
            try expectPixels(pixels);
        }
    }

    if (tested == 0) return error.SkipZigTest;
}

test "frames that are read back have the right pixels" {
    try expectValid(testReadback);
}

fn testReadback() !void {
    const device = try initDevice(null);
    defer device.deinit(testing.allocator);
    const ctx: *Context = try .create(testing.allocator, device, null);
    defer ctx.destroy();

    for (Device.target_formats) |format| {
        const frame = try draw(ctx, format, false, Cells{});
        defer frame.deinit();
        try expectPixels(frame.memory.pixels);
    }
}

test "linear frames are premultiplied in sRGB for presentation" {
    try expectValid(testAlpha);
}

fn testAlpha() !void {
    const device = try initDevice(null);
    defer device.deinit(testing.allocator);
    const ctx: *Context = try .create(testing.allocator, device, null);
    defer ctx.destroy();

    const format = vk.Format.r8g8b8a8_srgb;
    var values = defaultUniforms(format);
    for ([_][4]u8{
        .{ 255, 255, 255, 128 }, .{ 128, 128, 128, 128 }, .{ 32, 96, 192, 128 },
        .{ 255, 128, 0, 0 },     .{ 255, 128, 0, 1 },     .{ 64, 128, 192, 255 },
    }) |color| {
        values.bg_color = color;
        const frame = try drawWithUniforms(ctx, format, false, Cells{}, values);
        defer frame.deinit();
        const pixels = frame.memory.pixels;
        var expected = color;
        for (expected[0..3]) |*c| c.* = @intCast((@as(u16, c.*) * color[3] + 127) / 255);
        try expectPixel(pixels, width - 1, height - 1, expected);
        try expectPremultiplied(pixels[pixels.len - 4 ..], color[3]);
        // Opaque content on the same frame keeps its color and orientation.
        try expectPixel(pixels, 0, 0, cells[0]);
    }

    // Clear to the output of a custom shader. The first color can round to
    // RGB 195, alpha 138 in the sRGB target; the second is overbright.
    var target = Target.init(.{ .width = width, .height = height, .format = format });
    defer target.deinit();
    try target.setResolve(ctx, true);
    for ([_]Color{ @splat(0.543), .{ 1, 1, 1, 128.0 / 255.0 } }, [_]u8{ 138, 128 }) |color, alpha| {
        try testing.expectEqual(.ready, ctx.reserve(width, height, false));
        const recording = try ctx.begin(width, height);
        const pass = RenderPass.begin(.{
            .recording = recording,
            .attachments = &.{.{ .target = .{ .target = target }, .clear_color = color }},
        });
        pass.complete();
        const r = target.resolve.?;
        RenderPass.resolve(recording, r.texture, r.pipeline);
        const frame = try present(recording);
        defer frame.deinit();
        try expectPixel(frame.memory.pixels, 0, 0, @splat(alpha));
        try expectPremultiplied(frame.memory.pixels, alpha);
    }
}

fn expectPremultiplied(pixel: []const u8, alpha: u8) !void {
    try testing.expectEqual(alpha, pixel[3]);
    for (pixel[0..3]) |channel| try testing.expect(channel <= pixel[3]);
}

/// Non-premultiplied, sRGB, 0 to 1.
const Color = [4]f32;

fn toColor(v: [4]u8) Color {
    var result: Color = undefined;
    for (v, &result) |c, *r| r.* = @as(f32, @floatFromInt(c)) / 255;
    return result;
}

/// Blend `over` with an opaque color, in the space that the format implies.
fn blend(format: vk.Format, over: Color, under: [4]u8) [4]u8 {
    const linear = format == .r8g8b8a8_srgb;
    const below = toColor(under);
    var result: [4]u8 = .{ 0, 0, 0, 255 };
    for (0..3) |i| {
        const a = if (linear) linearize(over[i]) else over[i];
        const b = if (linear) linearize(below[i]) else below[i];
        const mixed = a * over[3] + b * (1 - over[3]);
        result[i] = @intFromFloat(@round(255 * if (linear) unlinearize(mixed) else mixed));
    }
    return result;
}

fn linearize(v: f32) f32 {
    return if (v <= 0.04045) v / 12.92 else std.math.pow(f32, (v + 0.055) / 1.055, 2.4);
}

fn unlinearize(v: f32) f32 {
    return if (v <= 0.0031308) v * 12.92 else std.math.pow(f32, v, 1.0 / 2.4) * 1.055 - 0.055;
}

fn expectPixel(pixels: []const u8, x: usize, y: usize, expected: [4]u8) !void {
    const actual = pixels[(y * width + x) * 4 ..][0..4];
    for (expected, actual) |e, a| if (@max(e, a) - @min(e, a) > 1) {
        std.debug.print("pixel {d},{d}: expected {any}, found {any}\n", .{ x, y, expected, actual });
        return error.TestUnexpectedResult;
    };
}

test "custom shader chains preserve orientation, color and alpha" {
    try expectValid(testCustomShaders);
}

fn testCustomShaders() !void {
    const device = try initDevice(null);
    defer device.deinit(testing.allocator);
    const ctx: *Context = try .create(testing.allocator, device, null);
    defer ctx.destroy();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "post.glsl", .data =
        \\void mainImage(out vec4 color, in vec2 pixel) {
        \\    vec4 c = texture(iChannel0, pixel / iResolution.xy);
        \\    color = vec4(c.gb, pixel.y < 12.0 ? 0.125 : 0.25, c.a);
        \\}
    });
    const path = try tmp.dir.realPathFileAlloc(testing.io, "post.glsl", testing.allocator);
    defer testing.allocator.free(path);
    const code = try shadertoy.loadFromFile(testing.allocator, path, .spirv);
    defer testing.allocator.free(code);
    const chain = [_][]const u32{ code, code, code };
    var globals = std.mem.zeroes(shadertoy.Uniforms);
    globals.resolution = .{ width, height, 1 };
    const uniforms = try Buffer(shadertoy.Uniforms).initFill(.{ .ctx = ctx }, &.{globals});
    defer uniforms.deinit();

    for (std.enums.values(@import("../../config.zig").Config.AlphaBlending)) |blending| {
        const api: Vulkan = .{
            .ctx = ctx,
            .device = device,
            .blending = blending,
            .width = width,
            .height = height,
        };
        var target = try api.initTarget(width, height);
        defer target.deinit();
        const sampler = try Vulkan.Sampler.init(api.samplerOptions());
        defer sampler.deinit();
        const a = try Texture.init(api.textureOptions(), width, height, null);
        defer a.deinit();
        const b = try Texture.init(api.textureOptions(), width, height, null);
        defer b.deinit();
        const textures = [_]Texture{ a, b };

        for (1..chain.len + 1) |count| {
            var set = try api.initShaders(testing.allocator, chain[0..count]);
            defer set.deinit(testing.allocator);
            try testing.expectEqual(count, set.post_pipelines.len);
            try testing.expectEqual(.ready, ctx.reserve(width, height, false));
            const recording = try ctx.begin(width, height);
            const clear: Color = .{ 0, 0.375, 0.5, 0.5 };
            const first = RenderPass.begin(.{
                .recording = recording,
                .attachments = &.{.{ .target = .{ .texture = a }, .clear_color = clear }},
            });
            first.complete();
            for (set.post_pipelines, 0..) |pipeline, i| {
                var pass = RenderPass.begin(.{
                    .recording = recording,
                    .attachments = &.{.{
                        .target = if (i + 1 == count)
                            .{ .target = target }
                        else
                            .{ .texture = textures[(i + 1) % 2] },
                        .clear_color = @splat(0),
                    }},
                });
                defer pass.complete();
                pass.step(.{
                    .pipeline = pipeline,
                    .uniforms = uniforms.buffer,
                    .textures = &.{textures[i % 2]},
                    .samplers = &.{sampler},
                    .draw = .{ .type = .triangle, .vertex_count = 3 },
                });
            }
            const frame = try present(recording);
            defer frame.deinit();
            for (0..height) |y| {
                var color = clear;
                for (0..count) |_| color = .{ color[1], color[2], if (y < 12) 0.125 else 0.25, color[3] };
                var expected: [4]u8 = .{ 0, 0, 0, 128 };
                for (color[0..3], expected[0..3]) |c, *v| {
                    v.* = @intFromFloat(@round(255 * if (blending.isLinear()) unlinearize(c) else c));
                }
                for (0..width) |x| try expectPixel(frame.memory.pixels, x, y, expected);
            }
        }
    }
}

test "cell backgrounds extend only into the requested padding" {
    try expectValid(testPadding);
}

fn testPadding() !void {
    const device = try initDevice(null);
    defer device.deinit(testing.allocator);
    const ctx: *Context = try .create(testing.allocator, device, null);
    defer ctx.destroy();
    const format = vk.Format.r8g8b8a8_unorm;
    const edges = [_]struct { usize, usize, usize }{
        .{ 0, 8, 0 }, .{ width - 1, 8, 3 }, .{ 8, 0, 0 }, .{ 8, height - 1, 4 },
    };
    inline for (.{ "left", "right", "up", "down" }, 0..) |side, i| {
        var values = defaultUniforms(format);
        values.grid_padding = .{ 1, 2, 12, 1 };
        @field(values.padding_extend, side) = true;
        const frame = try drawWithUniforms(ctx, format, false, Cells{}, values);
        defer frame.deinit();
        for (edges, 0..) |edge, j| {
            const x, const y, const cell = edge;
            try expectPixel(frame.memory.pixels, x, y, if (i == j) cells[cell] else bg_color);
        }
    }
}

test "text has the right pixels" {
    try expectValid(testText);
}

fn testText() !void {
    const device = try initDevice(null);
    defer device.deinit(testing.allocator);
    const ctx: *Context = try .create(testing.allocator, device, null);
    defer ctx.destroy();

    // Every texel is different, so that nothing can be off by one.
    const atlas_size = 16;
    var gray: [atlas_size * atlas_size]u8 = undefined;
    var bgra: [atlas_size * atlas_size][4]u8 = undefined;
    for (&gray, &bgra, 0..) |*g, *c, i| {
        const v: u8 = @intCast(i);
        g.* = v;
        // Premultiplied, so no component is more than the alpha.
        c.* = .{ v / 2, v / 3, v, v };
    }
    const texture_gray: Texture = try .init(
        .{ .ctx = ctx, .format = .r8_unorm },
        atlas_size,
        atlas_size,
        &gray,
    );
    defer texture_gray.deinit();
    // The font atlas is uploaded in a separate step.
    const texture_color: Texture = try .init(
        .{ .ctx = ctx, .format = .b8g8r8a8_unorm },
        atlas_size,
        atlas_size,
        null,
    );
    defer texture_color.deinit();
    try texture_color.replaceRegion(0, 0, atlas_size, atlas_size, std.mem.sliceAsBytes(&bgra));

    const glyphs = [_]shaders.CellText{
        .{
            .glyph_pos = .{ 2, 5 },
            .glyph_size = .{ 9, 7 },
            .bearings = .{ 3, 12 },
            .grid_pos = .{ 1, 1 },
            .color = .{ 250, 120, 10, 255 },
            .atlas = .grayscale,
        },
        .{
            .glyph_pos = .{ 4, 6 },
            .glyph_size = .{ 8, 9 },
            .bearings = .{ -2, 16 },
            .grid_pos = .{ 3, 0 },
            .color = @splat(255),
            .atlas = .color,
        },
    };

    const Text = struct {
        vertices: Buffer(shaders.CellText),
        textures: [2]?Texture,

        fn draw(self: @This(), pass: *RenderPass, frame: *const FrameData) void {
            Cells.draw(.{}, pass, frame);
            pass.step(.{
                .pipeline = frame.pipelines.cell_text,
                .uniforms = frame.uniforms.buffer,
                .buffers = &.{ self.vertices.buffer, frame.bg_cells.buffer },
                .textures = &self.textures,
                .draw = .{
                    .type = .triangle_strip,
                    .vertex_count = 4,
                    .instance_count = glyphs.len,
                },
            });
        }
    };
    const vertices: Buffer(shaders.CellText) = try .initFill(.{ .ctx = ctx }, &glyphs);
    defer vertices.deinit();

    for (Device.target_formats) |format| {
        const frame = try draw(ctx, format, false, Text{
            .vertices = vertices,
            .textures = .{ texture_gray, texture_color },
        });
        defer frame.deinit();

        for (0..height) |y| for (0..width) |x| {
            var expected = expectedPixel(x, y);
            for (glyphs) |glyph| {
                const left = @as(i32, glyph.grid_pos[0]) * cell_size + glyph.bearings[0];
                const top = (@as(i32, glyph.grid_pos[1]) + 1) * cell_size - glyph.bearings[1];
                const glyph_x = @as(i32, @intCast(x)) - left;
                const glyph_y = @as(i32, @intCast(y)) - top;
                if (glyph_x < 0 or glyph_x >= glyph.glyph_size[0]) continue;
                if (glyph_y < 0 or glyph_y >= glyph.glyph_size[1]) continue;
                const texel = (glyph.glyph_pos[1] + @as(usize, @intCast(glyph_y))) * atlas_size +
                    glyph.glyph_pos[0] + @as(usize, @intCast(glyph_x));

                const over: Color = switch (glyph.atlas) {
                    .grayscale => over: {
                        var over = toColor(glyph.color);
                        over[3] = toColor(@splat(gray[texel]))[0];
                        break :over over;
                    },
                    .color => over: {
                        const c = toColor(bgra[texel]);
                        break :over .{ c[2] / c[3], c[1] / c[3], c[0] / c[3], c[3] };
                    },
                };
                expected = blend(format, over, expected);
            }
            try expectPixel(frame.memory.pixels, x, y, expected);
        };
    }

    // An opaque, low-contrast glyph and a half-covered white glyph on black.
    var pair: [2]shaders.CellText = @splat(glyphs[0]);
    for (&pair) |*glyph| {
        glyph.glyph_size = .{ 1, 1 };
        glyph.bearings = .{ 0, cell_size };
    }
    pair[0].glyph_pos = .{ 15, 15 };
    pair[0].color = cells[5];
    pair[1].glyph_pos = .{ 0, 8 };
    pair[1].grid_pos = .{ 3, 1 };
    pair[1].color = @splat(255);
    const format = vk.Format.r8g8b8a8_srgb;
    for ([_]bool{ false, true }) |on| {
        pair[0].bools.no_min_contrast = on;
        const buffer: Buffer(shaders.CellText) = try .initFill(.{ .ctx = ctx }, &pair);
        defer buffer.deinit();
        const scene: Text = .{ .vertices = buffer, .textures = .{ texture_gray, texture_color } };
        var values = defaultUniforms(format);
        values.bg_color = .{ 0, 0, 0, 255 };
        values.min_contrast = 2;
        const contrast = try drawWithUniforms(ctx, format, false, scene, values);
        defer contrast.deinit();
        try expectPixel(contrast.memory.pixels, 16, 16, if (on) pair[0].color else @splat(255));

        values.min_contrast = 1;
        values.cursor_pos = .{ 0, 1 };
        values.cursor_color = .{ 255, 0, 0, 255 };
        values.bools.cursor_wide = on;
        const cursor = try drawWithUniforms(ctx, format, false, scene, values);
        defer cursor.deinit();
        try expectPixel(cursor.memory.pixels, 16, 16, if (on) values.cursor_color else pair[0].color);

        // At half coverage, linear blending gives sRGB 188. Weight correction
        // restores the 128 that gamma-encoded blending would have produced.
        values.bools.cursor_wide = false;
        values.bools.use_linear_correction = on;
        const corrected = try drawWithUniforms(ctx, format, false, scene, values);
        defer corrected.deinit();
        const gray_value: u8 = if (on) 128 else 188;
        try expectPixel(corrected.memory.pixels, 48, 16, .{ gray_value, gray_value, gray_value, 255 });
    }
}

/// Draws all images of an image state above the cells.
const Images = struct {
    state: *imagepkg.State,
    api: *Vulkan,

    fn draw(self: Images, pass: *RenderPass, frame: *const FrameData) void {
        Cells.draw(.{}, pass, frame);
        self.state.draw(
            self.api,
            frame.pipelines.image,
            frame.uniforms,
            pass,
            .kitty_above_text,
        );
    }
};

test "Kitty images have the right pixels" {
    const alloc = testing.allocator;
    const io = testing.io;
    const device = try initDevice(null);
    defer device.deinit(alloc);
    const ctx: *Context = try .create(alloc, device, null);
    defer ctx.destroy();
    var api: Vulkan = .{
        .device = device,
        .ctx = ctx,
        .blending = .native,
        .width = width,
        .height = height,
    };

    var t: terminal.Terminal = try .init(io, alloc, .{ .rows = rows, .cols = columns });
    defer t.deinit(alloc);
    t.width_px = columns * cell_size;
    t.height_px = rows * cell_size;
    var state: imagepkg.State = .empty;
    defer state.deinit(alloc);
    var render_state: terminal.RenderState = .empty;
    defer render_state.deinit(alloc);

    // One image of each format in the cell with the same index, and one that
    // is too large for the device.
    const image_width = 7;
    const image_height = 5;
    const Format = @FieldType(terminal.kitty.graphics.Image, "format");
    const formats = [_]struct { Format, usize }{
        .{ .gray, 1 }, .{ .gray_alpha, 2 }, .{ .rgb, 3 }, .{ .rgba, 4 }, .{ .gray, 1 },
    };
    const large = formats.len - 1;
    device.max_image_size = 100;
    const screen = t.screens.active;
    for (formats, 0..) |entry, i| {
        const image_format, const bpp = entry;
        const w: u32 = if (i == large) 101 else image_width;
        const data = try alloc.alloc(u8, w * image_height * bpp);
        for (data, 0..) |*v, j| v.* = @truncate(j * 7 + i);
        try screen.kitty_images.addImage(io, alloc, screen, .{
            .id = @intCast(i + 1),
            .width = w,
            .height = image_height,
            .format = image_format,
            .data = .{ .complete = data },
        });
        const pin = try screen.pages.trackPin(screen.pages.pin(.{ .active = .{
            .x = @intCast(i % columns),
            .y = @intCast(i / columns),
        } }).?);
        try screen.kitty_images.addPlacement(io, alloc, screen, @intCast(i + 1), 1, .{
            .location = .{ .pin = pin },
        });
    }
    try render_state.update(alloc, &t);
    state.kittyUpdate(alloc, &t, &render_state, null);
    try testing.expectEqual(formats.len, state.kitty_placements.items.len);

    for (Device.target_formats) |format| {
        // This image is left out, and it's known that it is.
        api.drawFrameStart();
        try testing.expect(!state.upload(alloc, &api));
        const frame = try draw(ctx, format, false, Images{ .state = &state, .api = &api });
        defer frame.deinit();
        try testing.expect(ctx.incomplete);

        for (0..height) |y| for (0..width) |x| {
            var expected = expectedPixel(x, y);
            const i = y / cell_size * columns + x / cell_size;
            const image_x = x % cell_size;
            const image_y = y % cell_size;
            if (x / cell_size < columns and i < large and
                image_x < image_width and image_y < image_height)
            {
                const image_format, const bpp = formats[i];
                var texel: [4]u8 = .{ 0, 0, 0, 255 };
                const start = (image_y * image_width + image_x) * bpp;
                for (texel[0..bpp], start..) |*v, j| v.* = @truncate(j * 7 + i);
                expected = blend(format, toColor(switch (image_format) {
                    .gray => .{ texel[0], texel[0], texel[0], 255 },
                    .gray_alpha => .{ texel[0], texel[0], texel[0], texel[1] },
                    .rgb, .rgba => texel,
                    .png => unreachable,
                }), expected);
            }
            try expectPixel(frame.memory.pixels, x, y, expected);
        };
    }

    // Without its placement the terminal still has the image, and we still
    // can't upload it. But nothing is missing from the frame anymore.
    screen.kitty_images.delete(io, alloc, &t, .{ .id = .{
        .delete = false,
        .image_id = large + 1,
    } });
    try render_state.update(alloc, &t);
    state.kittyUpdate(alloc, &t, &render_state, null);
    try testing.expectEqual(large, state.kitty_placements.items.len);
    api.drawFrameStart();
    try testing.expect(!state.upload(alloc, &api));
    const frame = try draw(
        ctx,
        Device.target_formats[0],
        false,
        Images{ .state = &state, .api = &api },
    );
    defer frame.deinit();
    try testing.expect(!ctx.incomplete);
}

test "leaving out hidden Kitty images doesn't change the picture" {
    const alloc = testing.allocator;
    const io = testing.io;
    const device = try initDevice(null);
    defer device.deinit(alloc);
    const ctx: *Context = try .create(alloc, device, null);
    defer ctx.destroy();
    var api: Vulkan = .{
        .device = device,
        .ctx = ctx,
        .blending = .native,
        .width = width,
        .height = height,
    };

    const Scene = struct {
        state: *imagepkg.State,
        api: *Vulkan,

        fn draw(self: @This(), pass: *RenderPass, frame: *const FrameData) void {
            for (std.enums.values(imagepkg.State.DrawPlacements)) |layer| {
                const pipeline: ?Pipeline = switch (layer) {
                    .kitty_below_bg => frame.pipelines.bg_color,
                    .kitty_below_text => frame.pipelines.cell_bg,
                    .kitty_above_text => null,
                    .overlay => continue,
                };
                if (pipeline) |v| pass.step(.{
                    .pipeline = v,
                    .uniforms = frame.uniforms.buffer,
                    .buffers = &.{ null, frame.bg_cells.buffer },
                    .draw = .{ .type = .triangle, .vertex_count = 3 },
                });
                self.state.draw(self.api, frame.pipelines.image, frame.uniforms, pass, layer);
            }
        }
    };

    var prng: std.Random.DefaultPrng = .init(0);
    const random = prng.random();
    var hidden: usize = 0;
    for (0..100) |scene| {
        errdefer std.debug.print("scene={}\n", .{scene});
        var t: terminal.Terminal = try .init(io, alloc, .{ .rows = rows, .cols = columns });
        defer t.deinit(alloc);
        t.width_px = columns * cell_size;
        t.height_px = rows * cell_size;
        const screen = t.screens.active;
        const storage = &screen.kitty_images;
        var stream = t.vtStream();
        defer stream.deinit();

        // The last one is animated.
        const image_width = 7;
        const image_height = 5;
        const Format = @FieldType(terminal.kitty.graphics.Image, "format");
        const formats = [_]struct { Format, usize }{
            .{ .rgb, 3 }, .{ .gray, 1 }, .{ .rgb, 3 }, .{ .gray_alpha, 2 }, .{ .rgba, 4 }, .{ .rgb, 3 },
        };
        for (formats, 1..) |entry, id| {
            const image_format, const bpp = entry;
            const data = try alloc.alloc(u8, image_width * image_height * bpp);
            random.bytes(data);
            try storage.addImage(io, alloc, screen, .{
                .id = @intCast(id),
                .width = image_width,
                .height = image_height,
                .format = image_format,
                .data = .{ .complete = data },
            });
        }
        stream.nextSlice("\x1b_Ga=f,i=6,f=32,s=1,v=1,X=1;/wAAgA==\x1b\\" ++
            "\x1b_Ga=a,i=6,c=2\x1b\\");
        try testing.expectEqual(.rgba, storage.imageById(formats.len).?.format);

        for (0..10) |i| {
            const pin = try screen.pages.trackPin(screen.pages.pin(.{ .active = .{
                .x = random.uintLessThan(u16, 2),
                .y = random.uintLessThan(u16, 2),
            } }).?);
            const offset = random.uintLessThan(u8, 4) == 0;
            const source = random.boolean();
            try storage.addPlacement(
                io,
                alloc,
                screen,
                random.intRangeAtMost(u32, 1, formats.len),
                @intCast(i + 1),
                .{
                    .location = .{ .pin = pin },
                    .x_offset = if (offset) random.uintLessThan(u32, cell_size) else 0,
                    .y_offset = if (offset) random.uintLessThan(u32, cell_size) else 0,
                    .source_x = if (source) random.uintLessThan(u32, image_width) else 0,
                    .source_y = if (source) random.uintLessThan(u32, image_height) else 0,
                    .source_width = if (source) random.uintAtMost(u32, image_width + 1) else 0,
                    .source_height = if (source) random.uintAtMost(u32, image_height + 1) else 0,
                    .columns = random.uintAtMost(u32, columns),
                    .rows = random.uintAtMost(u32, rows + 1),
                    .z = ([_]i32{ -1_500_000_000, -1, 0, 0, 1 })[random.uintLessThan(usize, 5)],
                },
            );
        }
        // Some then start above the top.
        if (random.boolean()) stream.nextSlice("\x1b[2H\n");

        var render_state: terminal.RenderState = .empty;
        defer render_state.deinit(alloc);
        try render_state.update(alloc, &t);
        var all: imagepkg.State = .empty;
        defer all.deinit(alloc);
        all.kittyUpdate(alloc, &t, &render_state, null);
        var uncovered: imagepkg.State = .empty;
        defer uncovered.deinit(alloc);
        uncovered.kittyUpdate(alloc, &t, &render_state, &api);
        hidden += all.kitty_placements.items.len - uncovered.kitty_placements.items.len;

        for (Device.target_formats) |format| {
            var values = defaultUniforms(format);
            if (random.boolean()) values.bg_color = .{ 10, 20, 30, 128 };
            var frames: [2]ExportedFrame = undefined;
            var count: usize = 0;
            defer for (frames[0..count]) |frame| frame.deinit();
            for ([_]*imagepkg.State{ &all, &uncovered }) |state| {
                api.drawFrameStart();
                try testing.expect(state.upload(alloc, &api));
                frames[count] = try drawWithUniforms(
                    ctx,
                    format,
                    false,
                    Scene{ .state = state, .api = &api },
                    values,
                );
                count += 1;
                try testing.expect(!ctx.incomplete);
            }
            for (0..height) |y| for (0..width) |x| {
                const i = (y * width + x) * 4;
                try expectPixel(frames[1].memory.pixels, x, y, frames[0].memory.pixels[i..][0..4].*);
            };
        }
    }
    try testing.expect(hidden > 100);
}

test "background images are placed right" {
    const device = try initDevice(null);
    defer device.deinit(testing.allocator);
    const ctx: *Context = try .create(testing.allocator, device, null);
    defer ctx.destroy();

    // Four parts of different sizes, one of them translucent.
    const image_width = 24;
    const image_height = 10;
    const split_x = 9;
    const split_y = 4;
    const colors = [_][4]u8{
        .{ 255, 0, 0, 255 }, .{ 0, 200, 0, 255 }, .{ 0, 0, 255, 255 }, .{ 250, 240, 100, 128 },
    };
    var data: [image_width * image_height][4]u8 = undefined;
    for (&data, 0..) |*v, i| {
        const right: usize = @intFromBool(i % image_width >= split_x);
        const bottom: usize = @intFromBool(i / image_width >= split_y);
        v.* = colors[bottom * 2 + right];
    }
    const texture: Texture = try .init(
        .{ .ctx = ctx, .format = .r8g8b8a8_srgb },
        image_width,
        image_height,
        std.mem.sliceAsBytes(&data),
    );
    defer texture.deinit();

    const BgImage = struct {
        vertices: Buffer(shaders.BgImage),
        texture: Texture,

        fn draw(self: @This(), pass: *RenderPass, frame: *const FrameData) void {
            pass.step(.{
                .pipeline = frame.pipelines.bg_image,
                .uniforms = frame.uniforms.buffer,
                .buffers = &.{self.vertices.buffer},
                .textures = &.{self.texture},
                .draw = .{ .type = .triangle, .vertex_count = 3 },
            });
        }
    };

    const Info = shaders.BgImage.Info;
    for (std.enums.values(Info.Fit)) |fit| {
        for (std.enums.values(Info.Position)) |position| for ([_]bool{ false, true }) |repeat| {
            errdefer std.debug.print("fit={t} position={t} repeat={}\n", .{ fit, position, repeat });
            const opacity = 0.8;
            const vertices: Buffer(shaders.BgImage) = try .initFill(.{ .ctx = ctx }, &.{.{
                .opacity = opacity,
                .info = .{ .position = position, .fit = fit, .repeat = repeat },
            }});
            defer vertices.deinit();

            const scale_x: f32 = @as(f32, width) / image_width;
            const scale_y: f32 = @as(f32, height) / image_height;
            const scale: [2]f32 = switch (fit) {
                .contain => @splat(@min(scale_x, scale_y)),
                .cover => @splat(@max(scale_x, scale_y)),
                .stretch => .{ scale_x, scale_y },
                .none => @splat(1),
            };
            // How much of the space around the image is before it.
            const i: f32 = @floatFromInt(@backingInt(position) % 3);
            const j: f32 = @floatFromInt(@backingInt(position) / 3);
            const offset: [2]f32 = .{
                (width - image_width * scale[0]) * i / 2,
                (height - image_height * scale[1]) * j / 2,
            };

            for (Device.target_formats) |format| {
                const frame = try draw(ctx, format, false, BgImage{
                    .vertices = vertices,
                    .texture = texture,
                });
                defer frame.deinit();

                var checked: usize = 0;
                for (0..height) |y| for (0..width) |x| {
                    var u = (@as(f32, @floatFromInt(x)) + 0.5 - offset[0]) / scale[0];
                    var v = (@as(f32, @floatFromInt(y)) + 0.5 - offset[1]) / scale[1];
                    if (repeat) {
                        u = @mod(u, image_width);
                        v = @mod(v, image_height);
                    }

                    // Leave out where the colors run into each other, and
                    // where rounding decides if it's outside of the image.
                    const near = for ([_]f32{ 0, split_x, image_width }) |edge| {
                        if (@abs(u - edge) < 0.499) break true;
                    } else for ([_]f32{ 0, split_y, image_height }) |edge| {
                        if (@abs(v - edge) < 0.499) break true;
                    } else false;
                    if (near) continue;
                    checked += 1;

                    const expected = if (u < 0 or v < 0 or u > image_width or v > image_height)
                        bg_color
                    else expected: {
                        const right: usize = @intFromBool(u > split_x);
                        const bottom: usize = @intFromBool(v > split_y);
                        var over = toColor(colors[bottom * 2 + right]);
                        over[3] *= opacity;
                        break :expected blend(format, over, bg_color);
                    };
                    try expectPixel(frame.memory.pixels, x, y, expected);
                };
                try testing.expect(checked > width * height / 2);
            }
        };
    }
}
