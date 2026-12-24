//! Tests that draw with a real device. They are skipped if there is none.
const std = @import("std");
const testing = std.testing;
const vk = @import("vulkan");
const math = @import("../../math.zig");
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
const shaders = @import("shaders.zig");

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
    return Device.init(testing.allocator, .{ .consumer = consumer }) catch |err| switch (err) {
        error.NoDevice, error.IncompatibleDriver, error.VulkanOutdated => error.SkipZigTest,
        else => err,
    };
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
    const uniforms: Buffer(shaders.Uniforms) = try .initFill(.{ .ctx = ctx }, &.{.{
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
    }});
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
    try expectValid(testExport);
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
