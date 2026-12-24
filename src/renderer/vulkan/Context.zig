//! The Vulkan state of one surface.
//!
//! This is allocated separately because the generic renderer copies its
//! graphics API by value. All of it is protected by the renderer's draw
//! mutex, except that a `Recording` belongs to the completion thread from
//! the time that it's submitted until its frame completes.
const Context = @This();

const std = @import("std");
const assert = @import("../../quirks.zig").inlineAssert;
const Allocator = std.mem.Allocator;
const vk = @import("vulkan");
const global = @import("../../global.zig");
const xev = global.xev;
const Device = @import("Device.zig");
const ExportedFrame = @import("../exported_frame.zig").ExportedFrame;
const ImagePool = @import("ImagePool.zig");
const MappedBuffer = @import("buffer.zig").MappedBuffer;
const MemoryPool = @import("MemoryPool.zig");
const Uploads = @import("Uploads.zig");

const log = std.log.scoped(.vulkan);

/// One frame being recorded and one on the GPU.
pub const frame_count = 2;

alloc: Allocator,
device: *Device,

/// The render thread's, or null in tests.
wakeup: ?*xev.Async,

images: ImagePool,

/// The image for the next frame. Null if it'll be read back instead.
reserved: ?ImagePool.Leased = null,

/// Set if exporting failed in a way that most likely won't go away by itself.
/// Then we don't try it for each frame, but only for as long as frames can be
/// read back instead.
export_failed: bool = false,

/// How the last frame was exported, in order to log changes.
exported: std.meta.Tag(ExportedFrame) = .dmabuf,

/// These are used in turn. The generic renderer never has more than
/// `frame_count` frames and they complete in order, so when it begins one
/// the next recording is free.
recordings: [frame_count]Recording,
next: usize = 0,

/// The number of frames that have begun, and how many of those the GPU is
/// done with. They complete in the order that they began, whether they
/// succeed or not.
begun: u64 = 0,
completed: std.atomic.Value(u64) = .init(0),

/// Resources that aren't needed anymore but that a frame may still use,
/// oldest first. These are only destroyed when the surface wakes up to draw,
/// when something is retired, or when the surface is hidden. So an idle
/// surface keeps what its last frame replaced and uploaded from until then.
retired: std.Deque(Retired) = .empty,

/// The number of resources that exist, including retired ones. There is
/// always room for this many in `retired`, so that retiring one can't fail.
resources: usize = 0,

/// Texture data that the next frame has to upload.
uploads: Uploads,

/// Set if the frame being drawn misses something. The generic renderer leaves
/// out images that it fails to upload or draw, and draws the rest. That's
/// better than nothing, but we must not claim that such a frame is complete.
incomplete: bool = false,

const Retired = struct {
    resource: Resource,
    /// The number of frames that have to complete first.
    after: u64,
};

pub const Resource = union(enum) {
    texture: struct {
        image: vk.Image,
        view: vk.ImageView,
        memory: MemoryPool.Allocation,
    },
    buffer: MemoryPool.Allocation,
    pipeline: vk.Pipeline,
};

/// `wakeup` is the render thread's. It must stay valid until `destroy`.
pub fn create(alloc: Allocator, device: *Device, wakeup: ?*xev.Async) !*Context {
    const self = try alloc.create(Context);
    errdefer alloc.destroy(self);
    self.* = .{
        .alloc = alloc,
        .device = device,
        .wakeup = wakeup,
        .images = try .init(alloc, device, wakeup),
        .recordings = undefined,
        .uploads = .{ .ctx = self },
    };

    errdefer self.images.deinit();

    var initialized: usize = 0;
    errdefer for (self.recordings[0..initialized]) |*recording| recording.deinit();
    for (&self.recordings) |*recording| {
        recording.* = try .init(self);
        initialized += 1;
    }

    return self;
}

/// No frame may be in flight, and all textures and buffers must be gone.
pub fn destroy(self: *Context) void {
    self.collect();
    self.device.memory_pool.trim(.zero);
    assert(self.resources == 0);
    self.uploads.deinit();
    self.retired.deinit(self.alloc);
    self.unreserve();
    for (&self.recordings) |*recording| recording.deinit();
    self.images.deinit();
    self.alloc.destroy(self);
}

/// Release everything that can be made again for the next frame. Textures and
/// uploads stay, because the generic renderer won't give us their data again.
///
/// No frame may be in flight.
pub fn releaseFrameResources(self: *Context) void {
    assert(self.completed.load(.acquire) == self.begun);
    self.collect();
    self.unreserve();
    self.images.clear();
    self.device.memory_pool.trim(.zero);
    for (&self.recordings) |*recording| recording.clearReadback();
    self.export_failed = false;
}

/// Wake up the render thread. This can be called from any thread.
pub fn wake(self: *const Context) void {
    const wakeup = self.wakeup orelse return;
    wakeup.notify() catch |err|
        log.warn("failed to wake up renderer err={}", .{err});
}

pub const Reservation = enum {
    ready,
    /// Every image is in use. The render thread is woken up when that changes.
    busy,
    /// The device was lost, so there is nothing to wait for.
    lost,
};

/// Make sure that the next `begin` has something to draw to. If `dmabuf` is
/// false the frame is read back to CPU memory.
pub fn reserve(self: *Context, width: u32, height: u32, dmabuf: bool) Reservation {
    // There is a reservation if a draw failed before it got to `begin`.
    self.unreserve();
    if (self.device.isLost()) return .lost;
    if (!dmabuf or self.export_failed or self.device.modifiers.len == 0) {
        // This rarely changes while the surface is visible, so don't keep
        // images that we most likely won't draw to again.
        self.images.trim();
        return .ready;
    }

    self.reserved = self.images.acquire(width, height) catch |err| switch (err) {
        error.Busy => return .busy,

        // Read this frame back so that there is something to show, but try
        // to export the next one.
        error.OutOfMemory,
        error.OutOfHostMemory,
        error.OutOfDeviceMemory,
        error.TooManyObjects,
        error.FdLimitReached,
        error.SystemResources,
        error.UnsupportedSize,
        => failed: {
            if (self.exported == .dmabuf) log.warn(
                "failed to get an image to export, presenting through CPU memory for now err={}",
                .{err},
            );
            break :failed null;
        },

        else => failed: {
            log.warn(
                "failed to export an image, presenting this surface through CPU memory err={}",
                .{err},
            );
            self.export_failed = true;
            break :failed null;
        },
    };

    return .ready;
}

fn unreserve(self: *Context) void {
    const reserved = self.reserved orelse return;
    reserved.dmabuf.deinit();
    self.reserved = null;
}

/// Begin recording a frame. If this succeeds the recording must be submitted.
pub fn begin(self: *Context, width: u32, height: u32) !*Recording {
    const recording = &self.recordings[self.next];
    recording.begin(self.reserved, width, height) catch |err| {
        // If this frame can't be read back either then the next one may as
        // well try to export. Without file descriptors both fail, and NVIDIA's
        // driver may keep refusing memory to read back to once there are some.
        if (self.reserved == null) self.export_failed = false;
        return err;
    };
    errdefer comptime unreachable;
    self.begun += 1;

    // The recording has it now.
    self.reserved = null;
    self.next = (self.next + 1) % frame_count;

    const exported: std.meta.Tag(ExportedFrame) = recording.output;
    if (exported != self.exported) {
        log.info("presenting frames as {t}", .{exported});
        self.exported = exported;
    }

    return recording;
}

/// Must be called before creating a resource. This makes sure that there's
/// room to retire it.
pub fn addResource(self: *Context) Allocator.Error!void {
    try self.retired.ensureTotalCapacity(self.alloc, self.resources + 1);
    self.resources += 1;
}

/// The resource was destroyed, or creating it failed.
pub fn removeResource(self: *Context) void {
    self.resources -= 1;
}

/// Create a buffer. It must be given to `retire` in the end.
pub fn createBuffer(self: *Context, kind: MemoryPool.Kind, size: usize) !MemoryPool.Allocation {
    try self.addResource();
    errdefer self.removeResource();
    return try self.device.memory_pool.allocBuffer(kind, size);
}

/// Destroy a resource once no frame uses it, which can be right away.
///
/// A frame that is still being recorded has begun, so this counts that too.
pub fn retire(self: *Context, resource: Resource) void {
    self.retired.pushBackAssumeCapacity(.{ .resource = resource, .after = self.begun });
    self.collect();
}

/// Destroy the retired resources that aren't in use anymore. This must be done
/// before a new frame allocates anything, because if that fails for lack of
/// memory then nothing else would ever release it.
pub fn collect(self: *Context) void {
    const completed = self.completed.load(.acquire);
    while (self.retired.front()) |retired| {
        if (retired.after > completed) return;
        _ = self.retired.popFront();
        switch (retired.resource) {
            .texture => |texture| {
                const vkd = self.device.vkd;
                vkd.destroyImageView(texture.view, null);
                vkd.destroyImage(texture.image, null);
                self.device.memory_pool.free(texture.memory);
            },
            .buffer => |buffer| self.device.memory_pool.free(buffer),
            .pipeline => |pipeline| self.device.vkd.destroyPipeline(pipeline, null),
        }
        self.removeResource();
    }
}

/// The commands that draw one frame, and what's needed to export it.
pub const Recording = struct {
    ctx: *Context,
    pool: vk.CommandPool,
    cmd: vk.CommandBufferProxy,

    /// Only exists if the last frame was read back.
    readback: ?Readback = null,

    /// What we draw to.
    width: u32 = 0,
    height: u32 = 0,
    image: vk.Image = .null,
    views: [Device.target_formats.len]vk.ImageView = @splat(.null),

    /// The frame to export. This is prepared before anything is recorded, so
    /// that a frame that is drawn can also be presented.
    output: ExportedFrame = undefined,

    /// The texture drawn by the previous pass, to sample in the next one.
    previous: vk.Image = .null,

    /// Set by `Frame.begin`. The generic renderer gets it back with the frame.
    images_version: u64 = undefined,

    /// Set if something is missing from the frame, see `Context.incomplete`.
    incomplete: bool = false,

    submission: Device.Submission = undefined,

    /// For the callback of the submission.
    userdata: *anyopaque = undefined,

    /// Set by the callback of the submission once the frame is presented.
    presented: std.Io.Event = .unset,

    fn init(ctx: *Context) !Recording {
        const device = ctx.device;
        const pool = try device.vkd.createCommandPool(&.{
            .flags = .{ .transient = true },
            .queue_family_index = device.queue_family,
        }, null);
        errdefer device.vkd.destroyCommandPool(pool, null);

        var cmd: [1]vk.CommandBuffer = undefined;
        try device.vkd.allocateCommandBuffers(&.{
            .command_pool = pool,
            .level = .primary,
            .command_buffer_count = 1,
        }, &cmd);

        return .{
            .ctx = ctx,
            .pool = pool,
            .cmd = .init(cmd[0], device.vkd.wrapper),
        };
    }

    fn deinit(self: *Recording) void {
        self.clearReadback();
        // This also frees the command buffer.
        self.ctx.device.vkd.destroyCommandPool(self.pool, null);
    }

    fn clearReadback(self: *Recording) void {
        if (self.readback) |*readback| readback.deinit(self.ctx.device.vkd);
        self.readback = null;
    }

    fn begin(
        self: *Recording,
        leased_: ?ImagePool.Leased,
        width: u32,
        height: u32,
    ) !void {
        const output: ExportedFrame = output: {
            if (leased_) |leased| {
                self.clearReadback();
                self.image = leased.image;
                self.views = leased.views;
                break :output .{ .dmabuf = leased.dmabuf };
            }

            if (self.readback) |*v| {
                if (v.width != width or v.height != height) self.clearReadback();
            }
            if (self.readback == null) {
                self.readback = try .init(self.ctx.device, width, height);
            }
            self.image = self.readback.?.image;
            self.views = self.readback.?.views;
            break :output .{ .memory = .{
                .width = width,
                .height = height,
                .pixels = try self.ctx.alloc.alloc(u8, self.readback.?.buffer.data.len),
                .alloc = self.ctx.alloc,
            } };
        };
        // The caller keeps the image if we fail.
        errdefer if (output == .memory) output.deinit();

        try self.ctx.device.vkd.resetCommandPool(self.pool, .{});
        try self.cmd.beginCommandBuffer(&.{ .flags = .{ .one_time_submit = true } });
        try self.ctx.uploads.record(self.cmd);

        self.output = output;
        self.width = width;
        self.height = height;
        self.previous = .null;
        self.presented.reset();
    }

    /// The view to draw with in one of `Device.target_formats`.
    pub fn view(self: *const Recording, format: vk.Format) vk.ImageView {
        return self.views[std.mem.indexOfScalar(vk.Format, &Device.target_formats, format).?];
    }

    /// Submit the frame. `callback` is always called on the completion
    /// thread, where it must call `finish`. Returns false if the frame was
    /// not submitted, so what it shows still has to be drawn.
    pub fn submit(
        self: *Recording,
        userdata: *anyopaque,
        callback: *const fn (*Device.Submission, Device.Submission.Result) void,
    ) bool {
        self.userdata = userdata;
        self.submission = .{ .callback = callback };
        self.incomplete = self.ctx.incomplete;

        const cmd: ?vk.CommandBuffer = cmd: {
            self.end() catch |err| {
                log.warn("failed to record a frame err={}", .{err});
                break :cmd null;
            };
            break :cmd self.cmd.handle;
        };

        const submitted = self.ctx.device.submit(&self.submission, cmd);
        if (submitted) self.ctx.uploads.commit();
        return submitted;
    }

    fn end(self: *Recording) !void {
        switch (self.output) {
            // Hand the image over to the consumer.
            .dmabuf => self.imageBarrier(.{
                .src_stage_mask = .{ .color_attachment_output = true },
                .src_access_mask = .{ .color_attachment_write = true },
                .old_layout = .color_attachment_optimal,
                .new_layout = .general,
                .src_queue_family_index = self.ctx.device.queue_family,
                .dst_queue_family_index = vk.QUEUE_FAMILY_FOREIGN_EXT,
                .image = self.image,
                .subresource_range = ImagePool.color_range,
            }),

            .memory => {
                self.imageBarrier(.{
                    .src_stage_mask = .{ .color_attachment_output = true },
                    .src_access_mask = .{ .color_attachment_write = true },
                    .dst_stage_mask = .{ .copy = true },
                    .dst_access_mask = .{ .transfer_read = true },
                    .old_layout = .color_attachment_optimal,
                    .new_layout = .transfer_src_optimal,
                    .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
                    .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
                    .image = self.image,
                    .subresource_range = ImagePool.color_range,
                });
                self.readback.?.copy(self.cmd);
            },
        }

        try self.cmd.endCommandBuffer();
    }

    fn imageBarrier(self: *Recording, barrier: vk.ImageMemoryBarrier2) void {
        self.cmd.pipelineBarrier2(&.{
            .image_memory_barrier_count = 1,
            .p_image_memory_barriers = &.{barrier},
        });
    }

    /// Returns the finished frame, or null if there is none to present. The
    /// caller owns it.
    pub fn finish(self: *Recording, result: Device.Submission.Result) ?ExportedFrame {
        const output = self.output;
        self.output = undefined;

        // The GPU doesn't use anything of this frame or earlier ones now.
        _ = self.ctx.completed.fetchAdd(1, .release);

        if (result != .complete) {
            output.deinit();
            return null;
        }

        switch (output) {
            .dmabuf => {},
            .memory => |memory| @memcpy(memory.pixels, self.readback.?.buffer.data),
        }

        return output;
    }

    /// Get the recording that a submission is part of.
    pub fn fromSubmission(submission: *Device.Submission) *Recording {
        return @fieldParentPtr("submission", submission);
    }
};

/// An image that is copied to CPU memory, for frames that can't be exported.
const Readback = struct {
    width: u32,
    height: u32,
    image: vk.Image,
    memory: vk.DeviceMemory,
    views: [Device.target_formats.len]vk.ImageView,
    buffer: MappedBuffer,

    fn init(device: *Device, width: u32, height: u32) !Readback {
        const vkd = device.vkd;
        const image = try vkd.createImage(&.{
            .p_next = &vk.ImageFormatListCreateInfo{
                .view_format_count = Device.target_formats.len,
                .p_view_formats = &Device.target_formats,
            },
            .flags = .{ .mutable_format = true },
            .image_type = .@"2d",
            .format = .r8g8b8a8_unorm,
            .extent = .{ .width = width, .height = height, .depth = 1 },
            .mip_levels = 1,
            .array_layers = 1,
            .samples = .{ .@"1" = true },
            .tiling = .optimal,
            .usage = .{ .color_attachment = true, .transfer_src = true },
            .sharing_mode = .exclusive,
            .initial_layout = .undefined,
        }, null);
        errdefer vkd.destroyImage(image, null);

        const memory = try device.allocate(
            vkd.getImageMemoryRequirements(image),
            .{},
            .{ .device_local = true },
            null,
        );
        errdefer vkd.freeMemory(memory, null);
        try vkd.bindImageMemory(image, memory, 0);

        const views = try ImagePool.createViews(vkd, image);
        errdefer for (views) |view| vkd.destroyImageView(view, null);

        // Coherent memory needs no invalidation, which could fail once the
        // frame is done. There always is some, but reading from it is very
        // slow if it isn't cached too.
        const buffer: MappedBuffer = try .init(
            .{ .device = device, .usage = .{ .transfer_dst = true } },
            @as(usize, width) * height * 4,
            .{ .host_coherent = true },
            .{ .host_cached = true },
        );

        return .{
            .width = width,
            .height = height,
            .image = image,
            .memory = memory,
            .views = views,
            .buffer = buffer,
        };
    }

    fn deinit(self: *const Readback, vkd: vk.DeviceProxy) void {
        self.buffer.deinit(vkd);
        for (self.views) |view| vkd.destroyImageView(view, null);
        vkd.destroyImage(self.image, null);
        vkd.freeMemory(self.memory, null);
    }

    fn copy(self: *const Readback, cmd: vk.CommandBufferProxy) void {
        cmd.copyImageToBuffer(
            self.image,
            .transfer_src_optimal,
            self.buffer.buffer,
            &.{.{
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
                .image_extent = .{
                    .width = self.width,
                    .height = self.height,
                    .depth = 1,
                },
            }},
        );
        cmd.pipelineBarrier2(&.{
            .buffer_memory_barrier_count = 1,
            .p_buffer_memory_barriers = &.{.{
                .src_stage_mask = .{ .copy = true },
                .src_access_mask = .{ .transfer_write = true },
                .dst_stage_mask = .{ .host = true },
                .dst_access_mask = .{ .host_read = true },
                .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
                .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
                .buffer = self.buffer.buffer,
                .offset = 0,
                .size = vk.WHOLE_SIZE,
            }},
        });
    }
};

const testing = std.testing;
const fake = @import("fake.zig");

/// Presents frames like `Frame` does, but only keeps them.
const TestPresenter = struct {
    frames: [frame_count]?ExportedFrame = @splat(null),
    len: usize = 0,

    fn submit(self: *TestPresenter, recording: *Recording) bool {
        return recording.submit(self, &completed);
    }

    fn completed(submission: *Device.Submission, result: Device.Submission.Result) void {
        const recording: *Recording = .fromSubmission(submission);
        const self: *TestPresenter = @ptrCast(@alignCast(recording.userdata));
        self.frames[self.len] = recording.finish(result);
        self.len += 1;
        recording.presented.set(global.io());
    }
};

test "a later release joins the fence wait and can supply the next frame" {
    if (comptime xev.dynamic) try xev.detect();
    var loop: xev.Loop = try .init(.{});
    defer loop.deinit();
    var wakeup: xev.Async = try .init();
    defer wakeup.deinit();
    var completion: xev.Completion = .{};
    var wakes: usize = 0;
    wakeup.wait(&loop, &completion, usize, &wakes, struct {
        fn f(
            count: ?*usize,
            _: *xev.Loop,
            _: *xev.Completion,
            r: xev.Async.WaitError!void,
        ) xev.CallbackAction {
            r catch unreachable;
            count.?.* += 1;
            return if (count.?.* == 1) .rearm else .disarm;
        }
    }.f);

    var driver: fake.Driver = undefined;
    try driver.init();
    errdefer driver.abort();
    try driver.start();
    const ctx: *Context = try .create(testing.allocator, &driver.device, &wakeup);
    var held: [ImagePool.capacity]ImagePool.Leased = undefined;
    for (&held) |*image| image.* = try ctx.images.acquire(10, 10);
    fake.setImageBusy(0, true);
    held[0].dmabuf.deinit();
    try testing.expectEqual(.busy, ctx.reserve(10, 10, true));

    // B is released after we have started watching A, but is also busy.
    fake.setImageBusy(1, true);
    held[1].dmabuf.deinit();
    try loop.run(.no_wait);
    try testing.expectEqual(1, wakes);
    try testing.expectEqual(.busy, ctx.reserve(10, 10, true));
    fake.setImageBusy(1, false);
    try loop.run(.until_done);
    try testing.expectEqual(2, wakes);
    try testing.expectEqual(.ready, ctx.reserve(10, 10, true));
    try testing.expectEqual(held[1].image, ctx.reserved.?.image);

    var presenter: TestPresenter = .{};
    const recording = try ctx.begin(10, 10);
    try testing.expect(presenter.submit(recording));
    fake.complete(1);
    recording.presented.waitUncancelable(testing.io);
    presenter.frames[0].?.deinit();
    for (held[2..]) |image| image.dmabuf.deinit();
    ctx.releaseFrameResources();
    ctx.destroy();
    driver.stop();
    try driver.deinit();
}

test "a frame is presented when the GPU is done with it" {
    var driver: fake.Driver = undefined;
    try driver.init();
    errdefer driver.abort();
    try driver.start();
    const ctx: *Context = try .create(testing.allocator, &driver.device, null);

    var presenter: TestPresenter = .{};
    try testing.expectEqual(.ready, ctx.reserve(10, 10, true));
    const recording = try ctx.begin(10, 10);
    try testing.expect(presenter.submit(recording));

    // This is what a sync draw waits for.
    try testing.expectError(error.Timeout, recording.presented.waitTimeout(
        testing.io,
        .{ .duration = .{ .raw = .fromMilliseconds(5), .clock = .awake } },
    ));
    fake.complete(1);
    recording.presented.waitUncancelable(testing.io);
    try testing.expectEqual(10, presenter.frames[0].?.dmabuf.width);

    // Closing the surface doesn't take the frame away from the apprt.
    ctx.releaseFrameResources();
    ctx.destroy();
    driver.stop();
    presenter.frames[0].?.deinit();
    try driver.deinit();
}

test "a surface with withheld releases does not stall another surface" {
    var driver: fake.Driver = undefined;
    try driver.init();
    errdefer driver.abort();
    try driver.start();
    const a: *Context = try .create(testing.allocator, &driver.device, null);
    const b: *Context = try .create(testing.allocator, &driver.device, null);
    var held: [ImagePool.capacity]ExportedFrame = undefined;
    for (&held, 0..) |*frame, i| {
        var first: TestPresenter = .{};
        var second: TestPresenter = .{};
        try testing.expectEqual(.ready, a.reserve(10, 10, true));
        const ra = try a.begin(10, 10);
        try testing.expect(first.submit(ra));
        try testing.expectEqual(.ready, b.reserve(10, 10, true));
        const rb = try b.begin(10, 10);
        try testing.expect(second.submit(rb));
        fake.complete(2 * (i + 1));
        ra.presented.waitUncancelable(testing.io);
        rb.presented.waitUncancelable(testing.io);
        frame.* = first.frames[0].?;
        second.frames[0].?.deinit();
    }

    try testing.expectEqual(.busy, a.reserve(10, 10, true));
    var presenter: TestPresenter = .{};
    try testing.expectEqual(.ready, b.reserve(10, 10, true));
    const next = try b.begin(10, 10);
    try testing.expect(presenter.submit(next));
    fake.complete(2 * held.len + 1);
    next.presented.waitUncancelable(testing.io);
    presenter.frames[0].?.deinit();
    for (held) |frame| frame.deinit();
    for ([_]*Context{ a, b }) |ctx| {
        ctx.releaseFrameResources();
        ctx.destroy();
    }
    driver.stop();
    try driver.deinit();
}

test "a frame that fails releases its image" {
    var driver: fake.Driver = undefined;
    try driver.init();
    errdefer driver.abort();
    try driver.start();
    const ctx: *Context = try .create(testing.allocator, &driver.device, null);
    var presenter: TestPresenter = .{};

    // The commands couldn't be recorded.
    driver.wrapper.dispatch.vkEndCommandBuffer = &fake.endCommandBufferOutOfMemory;
    try testing.expectEqual(.ready, ctx.reserve(10, 10, true));
    const recording = try ctx.begin(10, 10);
    try testing.expect(!presenter.submit(recording));
    recording.presented.waitUncancelable(testing.io);
    try testing.expectEqual(1, presenter.len);
    try testing.expectEqual(null, presenter.frames[0]);

    // Nothing holds on to an image.
    ctx.images.clear();
    for (ctx.images.entries) |entry| try testing.expectEqual(null, entry);

    ctx.releaseFrameResources();
    ctx.destroy();
    driver.stop();
    try driver.deinit();
}

test "a reservation that isn't used is returned" {
    var driver: fake.Driver = undefined;
    try driver.init();
    errdefer driver.abort();
    const ctx: *Context = try .create(testing.allocator, &driver.device, null);

    for (0..ImagePool.capacity * 2) |_| {
        try testing.expectEqual(.ready, ctx.reserve(10, 10, true));
    }

    // Beginning a frame fails, and the next one can still have the image.
    driver.wrapper.dispatch.vkBeginCommandBuffer = &fake.beginCommandBufferOutOfMemory;
    try testing.expectError(error.OutOfHostMemory, ctx.begin(10, 10));
    try testing.expectEqual(0, ctx.next);
    try testing.expectEqual(.ready, ctx.reserve(10, 10, true));

    ctx.releaseFrameResources();
    ctx.destroy();
    try driver.deinit();
}

test "frames that can't be exported are read back" {
    var driver: fake.Driver = undefined;
    try driver.init();
    errdefer driver.abort();
    try driver.start();
    const ctx: *Context = try .create(testing.allocator, &driver.device, null);
    var presenter: TestPresenter = .{};
    @memset(&fake.mapped, 42);

    // An error that can go away only affects one frame.
    fake.fail_after = 0;
    try testing.expectEqual(.ready, ctx.reserve(10, 10, true));
    try testing.expect(!ctx.export_failed);
    fake.fail_after = null;
    const recording = try ctx.begin(10, 10);
    try testing.expect(presenter.submit(recording));
    fake.complete(1);
    recording.presented.waitUncancelable(testing.io);
    const memory = presenter.frames[0].?.memory;
    try testing.expectEqual(10 * 10 * 4, memory.pixels.len);
    try testing.expect(std.mem.allEqual(u8, memory.pixels, 42));
    presenter.frames[0].?.deinit();

    // Any other error means that exporting doesn't work.
    driver.wrapper.dispatch.vkGetMemoryFdKHR = &fake.getMemoryFdUnknown;
    try testing.expectEqual(.ready, ctx.reserve(10, 10, true));
    try testing.expect(ctx.export_failed);
    try testing.expectEqual(null, ctx.reserved);

    ctx.releaseFrameResources();
    try testing.expectEqual(frame_count, fake.liveObjects());
    ctx.destroy();
    driver.stop();
    try driver.deinit();
}

test "exporting is tried again if frames can't be read back" {
    var driver: fake.Driver = undefined;
    try driver.init();
    errdefer driver.abort();
    try driver.start();
    const ctx: *Context = try .create(testing.allocator, &driver.device, null);
    var presenter: TestPresenter = .{};
    const getMemoryFd = driver.wrapper.dispatch.vkGetMemoryFdKHR;

    // Exporting fails for good, but frames can be read back.
    driver.wrapper.dispatch.vkGetMemoryFdKHR = &fake.getMemoryFdUnknown;
    try testing.expectEqual(.ready, ctx.reserve(10, 10, true));
    try testing.expect(presenter.submit(try ctx.begin(10, 10)));
    fake.complete(1);
    ctx.recordings[0].presented.waitUncancelable(testing.io);
    presenter.frames[0].?.deinit();

    // So the next frame doesn't try to export, even if that would work now.
    driver.wrapper.dispatch.vkGetMemoryFdKHR = getMemoryFd;
    try testing.expectEqual(.ready, ctx.reserve(20, 20, true));
    try testing.expectEqual(null, ctx.reserved);

    // It can't be read back, so the one after that does.
    fake.fail_after = 0;
    try testing.expectError(error.OutOfDeviceMemory, ctx.begin(20, 20));
    fake.fail_after = null;
    try testing.expectEqual(.ready, ctx.reserve(20, 20, true));
    try testing.expect(ctx.reserved != null);

    ctx.releaseFrameResources();
    try testing.expectEqual(frame_count, fake.liveObjects());
    ctx.destroy();
    driver.stop();
    try driver.deinit();
}

test "images are destroyed when frames aren't exported anymore" {
    var driver: fake.Driver = undefined;
    try driver.init();
    errdefer driver.abort();
    const ctx: *Context = try .create(testing.allocator, &driver.device, null);

    // The apprt still has one image, and the other is free.
    const used = try ctx.images.acquire(10, 10);
    const free = try ctx.images.acquire(10, 10);
    free.dmabuf.deinit();
    const count = fake.liveObjects();
    try testing.expectEqual(.ready, ctx.reserve(10, 10, false));
    const trimmed = fake.liveObjects();
    try testing.expect(trimmed < count);

    // The last one goes once it's released.
    try testing.expectEqual(.ready, ctx.reserve(10, 10, false));
    try testing.expectEqual(trimmed, fake.liveObjects());
    used.dmabuf.deinit();
    try testing.expectEqual(.ready, ctx.reserve(10, 10, false));
    try testing.expectEqual(frame_count, fake.liveObjects());

    ctx.releaseFrameResources();
    ctx.destroy();
    try driver.deinit();
}

test "reserve is busy until the apprt releases a frame" {
    var driver: fake.Driver = undefined;
    try driver.init();
    errdefer driver.abort();
    const ctx: *Context = try .create(testing.allocator, &driver.device, null);

    var used: [ImagePool.capacity]ImagePool.Leased = undefined;
    for (&used) |*v| {
        try testing.expectEqual(.ready, ctx.reserve(10, 10, true));
        v.* = ctx.reserved.?;
        ctx.reserved = null;
    }
    try testing.expectEqual(.busy, ctx.reserve(10, 10, true));
    used[0].dmabuf.deinit();
    try testing.expectEqual(.ready, ctx.reserve(10, 10, true));

    driver.device.lost.store(true, .release);
    try testing.expectEqual(.lost, ctx.reserve(10, 10, true));

    for (used[1..]) |v| v.dmabuf.deinit();
    ctx.releaseFrameResources();
    ctx.destroy();
    try driver.deinit();
}

test "reload and close retire postprocess pipelines after their frames" {
    const Shaders = @import("shaders.zig").Shaders;
    var driver: fake.Driver = undefined;
    try driver.init();
    errdefer driver.abort();
    try driver.start();
    const ctx: *Context = try .create(testing.allocator, &driver.device, null);
    const format = Device.target_formats[0];
    _ = try driver.device.builtinPipelines(format);
    const baseline = fake.liveObjects();
    const chain = [_][]const u32{ &.{1}, &.{2} };

    // Fail the second pipeline after creating the vertex module, the first
    // fragment module and pipeline, and the second fragment module.
    fake.fail_after = 4;
    var failed = try Shaders.init(testing.allocator, ctx, format, &chain);
    try testing.expectEqual(0, failed.post_pipelines.len);
    failed.deinit(testing.allocator);
    try testing.expectEqual(baseline, fake.liveObjects());
    try testing.expectEqual(0, ctx.resources);
    fake.fail_after = null;

    var presenter: TestPresenter = .{};
    for (0..frame_count) |i| {
        var set = try Shaders.init(testing.allocator, ctx, format, &chain);
        try testing.expectEqual(chain.len, set.post_pipelines.len);
        try testing.expectEqual(.ready, ctx.reserve(10, 10, true));
        const recording = try ctx.begin(10, 10);
        try testing.expect(presenter.submit(recording));
        const live = fake.liveObjects();
        set.deinit(testing.allocator);
        try testing.expectEqual(live, fake.liveObjects());
        try testing.expectEqual((i + 1) * chain.len, ctx.resources);
    }

    fake.complete(frame_count);
    driver.stop();
    for (presenter.frames) |frame| frame.?.deinit();
    ctx.releaseFrameResources();
    try testing.expectEqual(baseline, fake.liveObjects());
    ctx.destroy();
    try driver.deinit();
}

test "a retired resource stays until the frames that can use it complete" {
    var driver: fake.Driver = undefined;
    try driver.init();
    errdefer driver.abort();
    try driver.start();
    const ctx: *Context = try .create(testing.allocator, &driver.device, null);
    var presenter: TestPresenter = .{};

    // Nothing uses this one.
    ctx.retire(.{ .buffer = try ctx.createBuffer(.frame, 1) });
    try testing.expectEqual(0, ctx.resources);

    // The first frame can use this one.
    const early = try ctx.createBuffer(.frame, 1);
    try testing.expectEqual(.ready, ctx.reserve(10, 10, true));
    const first = try ctx.begin(10, 10);
    try testing.expect(presenter.submit(first));
    ctx.retire(.{ .buffer = early });
    try testing.expectEqual(1, ctx.resources);

    // This is what an image does for each placement, while it's drawn. That
    // the frame isn't submitted in the end doesn't change that the first one
    // is still in flight.
    try testing.expectEqual(.ready, ctx.reserve(10, 10, true));
    const second = try ctx.begin(10, 10);
    ctx.retire(.{ .buffer = try ctx.createBuffer(.frame, 1) });
    driver.wrapper.dispatch.vkEndCommandBuffer = &fake.endCommandBufferOutOfMemory;
    try testing.expect(!presenter.submit(second));
    ctx.collect();
    try testing.expectEqual(2, ctx.resources);

    // Another surface can get further than us on the same device.
    const other: *Context = try .create(testing.allocator, &driver.device, null);
    other.retire(.{ .buffer = try other.createBuffer(.frame, 1) });
    try testing.expectEqual(0, other.resources);
    other.destroy();

    fake.complete(1);
    second.presented.waitUncancelable(testing.io);
    ctx.collect();
    try testing.expectEqual(0, ctx.resources);

    presenter.frames[0].?.deinit();
    ctx.releaseFrameResources();
    ctx.destroy();
    driver.stop();
    try driver.deinit();
}
