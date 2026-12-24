//! Texture data that is on its way to the GPU.
//!
//! The generic renderer considers a texture uploaded once we've taken its
//! data, and doesn't give it to us again. But the frame that needs it can
//! still fail after that. So we only keep the data here, in memory that the
//! GPU can copy from. Every frame that begins starts with commands for all of
//! these uploads, and they're forgotten when one of those frames is submitted.
//!
//! The renderer's draw mutex must be held for all of this.
const Uploads = @This();

const std = @import("std");
const vk = @import("vulkan");
const Context = @import("Context.zig");
const ImagePool = @import("ImagePool.zig");
const MemoryPool = @import("MemoryPool.zig");

ctx: *Context,

/// The textures that the next frame has to prepare. This has every new
/// texture, also without data, because a shader can't be given one that was
/// never prepared.
textures: std.AutoArrayHashMapUnmanaged(vk.Image, Pending) = .empty,

/// What to copy to them, in order.
copies: std.ArrayList(Copy) = .empty,

/// Only used by `record`.
barriers: std.ArrayList(vk.ImageMemoryBarrier2) = .empty,

const Pending = struct {
    /// Whether it was never prepared before.
    new: bool,
    /// Whether there is anything in `copies` for it.
    written: bool = false,
};

const Copy = struct {
    image: vk.Image,
    region: vk.Rect2D,
    staging: MemoryPool.Allocation,

    /// Whether this must wait for the copies before it. If a frame fails, the
    /// next one can write to a part of the texture that is already in here.
    ordered: bool,
};

pub fn deinit(self: *Uploads) void {
    const alloc = self.ctx.alloc;
    self.textures.deinit(alloc);
    self.copies.deinit(alloc);
    self.barriers.deinit(alloc);
}

/// Add a texture that was just created.
pub fn addTexture(self: *Uploads, image: vk.Image) !void {
    try self.textures.putNoClobber(self.ctx.alloc, image, .{ .new = true });
}

/// Write to a region of a texture. Nothing changes if this fails.
pub fn write(self: *Uploads, image: vk.Image, region: vk.Rect2D, data: []const u8) !void {
    const alloc = self.ctx.alloc;
    try self.textures.ensureUnusedCapacity(alloc, 1);
    try self.copies.ensureUnusedCapacity(alloc, 1);
    const staging = try self.ctx.createBuffer(.staging, data.len);
    errdefer comptime unreachable;

    @memcpy(staging.data()[0..data.len], data);
    const gop = self.textures.getOrPutAssumeCapacity(image);
    if (!gop.found_existing) gop.value_ptr.* = .{ .new = false };
    // If frames keep failing, the same part can be written many times before
    // it's ever uploaded. Only the last one matters.
    if (gop.value_ptr.written) self.removeCopies(image, region);
    self.copies.appendAssumeCapacity(.{
        .image = image,
        .region = region,
        .staging = staging,
        .ordered = gop.value_ptr.written,
    });
    gop.value_ptr.written = true;
}

/// Forget about a texture that is about to be destroyed.
pub fn removeTexture(self: *Uploads, image: vk.Image) void {
    const pending = self.textures.fetchSwapRemove(image) orelse return;
    if (pending.value.written) self.removeCopies(image, null);
}

/// Remove the copies to a texture, or only those that are within a region.
fn removeCopies(self: *Uploads, image: vk.Image, within: ?vk.Rect2D) void {
    var i: usize = 0;
    while (i < self.copies.items.len) {
        const copy = self.copies.items[i];
        if (copy.image == image and (within == null or contains(within.?, copy.region))) {
            _ = self.copies.orderedRemove(i);
            self.ctx.retire(.{ .buffer = copy.staging });
        } else i += 1;
    }
}

fn contains(outer: vk.Rect2D, inner: vk.Rect2D) bool {
    return inner.offset.x >= outer.offset.x and
        inner.offset.y >= outer.offset.y and
        inner.offset.x + @as(i64, inner.extent.width) <= outer.offset.x + @as(i64, outer.extent.width) and
        inner.offset.y + @as(i64, inner.extent.height) <= outer.offset.y + @as(i64, outer.extent.height);
}

/// Record everything. This has to be done again for the next frame, unless
/// this one is submitted.
pub fn record(self: *Uploads, cmd: vk.CommandBufferProxy) !void {
    const images = self.textures.keys();
    if (images.len == 0) return;
    try self.barriers.resize(self.ctx.alloc, images.len);

    for (self.barriers.items, images, self.textures.values()) |*barrier, image, texture| {
        barrier.* = .{
            // Earlier frames may still be reading it.
            .src_stage_mask = if (texture.new) .{} else .{ .fragment_shader = true },
            .dst_stage_mask = .{ .copy = true },
            .dst_access_mask = .{ .transfer_write = true },
            .old_layout = if (texture.new) .undefined else .shader_read_only_optimal,
            .new_layout = .transfer_dst_optimal,
            .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
            .image = image,
            .subresource_range = ImagePool.color_range,
        };
    }
    self.recordBarriers(cmd);

    for (self.copies.items) |copy| {
        if (copy.ordered) cmd.pipelineBarrier2(&.{
            .memory_barrier_count = 1,
            .p_memory_barriers = &.{.{
                .src_stage_mask = .{ .copy = true },
                .src_access_mask = .{ .transfer_write = true },
                .dst_stage_mask = .{ .copy = true },
                .dst_access_mask = .{ .transfer_write = true },
            }},
        });

        cmd.copyBufferToImage(
            copy.staging.block.buffer.?.buffer,
            copy.image,
            .transfer_dst_optimal,
            &.{.{
                .buffer_offset = copy.staging.offset,
                .buffer_row_length = 0,
                .buffer_image_height = 0,
                .image_subresource = .{
                    .aspect_mask = .{ .color = true },
                    .mip_level = 0,
                    .base_array_layer = 0,
                    .layer_count = 1,
                },
                .image_offset = .{
                    .x = copy.region.offset.x,
                    .y = copy.region.offset.y,
                    .z = 0,
                },
                .image_extent = .{
                    .width = copy.region.extent.width,
                    .height = copy.region.extent.height,
                    .depth = 1,
                },
            }},
        );
    }

    for (self.barriers.items) |*barrier| {
        barrier.src_stage_mask = .{ .copy = true };
        barrier.src_access_mask = .{ .transfer_write = true };
        barrier.dst_stage_mask = .{ .fragment_shader = true };
        barrier.dst_access_mask = .{ .shader_sampled_read = true };
        barrier.old_layout = .transfer_dst_optimal;
        barrier.new_layout = .shader_read_only_optimal;
    }
    self.recordBarriers(cmd);
}

fn recordBarriers(self: *const Uploads, cmd: vk.CommandBufferProxy) void {
    cmd.pipelineBarrier2(&.{
        .image_memory_barrier_count = @intCast(self.barriers.items.len),
        .p_image_memory_barriers = self.barriers.items.ptr,
    });
}

/// The last frame that these were recorded for was submitted, so forget them.
pub fn commit(self: *Uploads) void {
    for (self.copies.items) |copy| self.ctx.retire(.{ .buffer = copy.staging });
    self.copies.clearRetainingCapacity();
    self.textures.clearRetainingCapacity();
}

const testing = std.testing;
const fake = @import("fake.zig");
const Device = @import("Device.zig");
const Texture = @import("Texture.zig");
const Vulkan = @import("../Vulkan.zig");

/// Submits an empty frame, or one that fails.
fn testSubmit(ctx: *Context, fail: bool) !*Context.Recording {
    const S = struct {
        fn completed(submission: *Device.Submission, result: Device.Submission.Result) void {
            const recording: *Context.Recording = .fromSubmission(submission);
            if (recording.finish(result)) |frame| frame.deinit();
            recording.presented.set(testing.io);
        }
    };

    try testing.expectEqual(.ready, ctx.reserve(10, 10, true));
    const recording = try ctx.begin(10, 10);
    var unused: u8 = 0;
    try testing.expectEqual(!fail, recording.submit(&unused, &S.completed));
    return recording;
}

/// Also waits until the frame completes.
fn testFrame(ctx: *Context, fail: bool) !void {
    const recording = try testSubmit(ctx, fail);
    recording.presented.waitUncancelable(testing.io);
}

test "an upload is repeated until its frame is submitted" {
    var driver: fake.Driver = undefined;
    try driver.init();
    errdefer driver.abort();
    fake.complete(std.math.maxInt(u64));
    try driver.start();
    const ctx: *Context = try .create(testing.allocator, &driver.device, null);

    const texture: Texture = try .init(.{ .ctx = ctx, .format = .r8_unorm }, 2, 2, "abcd");
    const end = driver.wrapper.dispatch.vkEndCommandBuffer;
    driver.wrapper.dispatch.vkEndCommandBuffer = &fake.endCommandBufferOutOfMemory;
    try testFrame(ctx, true);
    driver.wrapper.dispatch.vkEndCommandBuffer = end;
    try testing.expectEqual(1, fake.copies);

    // The next one doesn't even begin.
    const begin = driver.wrapper.dispatch.vkBeginCommandBuffer;
    driver.wrapper.dispatch.vkBeginCommandBuffer = &fake.beginCommandBufferOutOfMemory;
    try testing.expectEqual(.ready, ctx.reserve(10, 10, true));
    try testing.expectError(error.OutOfHostMemory, ctx.begin(10, 10));
    driver.wrapper.dispatch.vkBeginCommandBuffer = begin;

    // Nor does hiding the surface lose the upload.
    ctx.releaseFrameResources();
    try testing.expectEqualStrings("abcd", ctx.uploads.copies.items[0].staging.data()[0..4]);

    try testFrame(ctx, false);
    try testing.expectEqual(2, fake.copies);
    try testFrame(ctx, false);
    try testing.expectEqual(2, fake.copies);
    // Only the texture is left.
    ctx.collect();
    try testing.expectEqual(1, ctx.resources);

    texture.deinit();
    ctx.releaseFrameResources();
    ctx.destroy();
    driver.stop();
    try driver.deinit();
}

test "memory of a completed upload is there for the next one" {
    var driver: fake.Driver = undefined;
    try driver.init();
    errdefer driver.abort();
    try driver.start();
    const ctx: *Context = try .create(testing.allocator, &driver.device, null);
    var api: Vulkan = .{
        .device = &driver.device,
        .ctx = ctx,
        .blending = .native,
        .width = 10,
        .height = 10,
    };

    // This takes a whole block of staging memory, which is still in use when
    // the frame is submitted.
    const data = try testing.allocator.alloc(u8, MemoryPool.block_size);
    defer testing.allocator.free(data);
    @memset(data, 0);
    driver.device.max_image_size = 4096;
    const width = 4096;
    const height = MemoryPool.block_size / width;
    const texture: Texture = try .init(
        .{ .ctx = ctx, .format = .r8_unorm },
        width,
        height,
        data,
    );
    const recording = try testSubmit(ctx, false);
    fake.complete(std.math.maxInt(u64));
    recording.presented.waitUncancelable(testing.io);

    // There's no memory for another block.
    fake.fail_after = 0;
    defer fake.fail_after = null;
    api.drawFrameStart();
    try texture.replaceRegion(0, 0, width, height, data);
    fake.fail_after = null;

    texture.deinit();
    ctx.releaseFrameResources();
    ctx.destroy();
    driver.stop();
    try driver.deinit();
}

test "a video doesn't allocate memory for every picture" {
    var driver: fake.Driver = undefined;
    try driver.init();
    errdefer driver.abort();
    try driver.start();
    const ctx: *Context = try .create(testing.allocator, &driver.device, null);
    driver.device.max_image_size = 4096;

    const width = 4096;
    const height = MemoryPool.block_size / width + 1;
    const data = try testing.allocator.alloc(u8, width * height);
    defer testing.allocator.free(data);
    @memset(data, 0);
    fake.image_size = data.len;
    const opts: Texture.Options = .{ .ctx = ctx, .format = .r8_unorm };

    // Each picture replaces the last one, whose frame is still being drawn.
    var texture: Texture = try .init(opts, width, height, data);
    var allocations: usize = undefined;
    for (0..10) |i| {
        const recording = try testSubmit(ctx, false);
        const next: Texture = try .init(opts, width, height, data);
        // The GPU can still read these.
        try testing.expect(next.memory.block != texture.memory.block);
        const staging = ctx.uploads.copies.items[0].staging;
        for (0..ctx.retired.len) |k| switch (ctx.retired.at(k).resource) {
            .buffer => |buffer| try testing.expect(buffer.block != staging.block),
            else => {},
        };
        texture.deinit();
        texture = next;

        fake.complete(i + 1);
        recording.presented.waitUncancelable(testing.io);
        ctx.collect();
        // Up to here every frame also made an image to draw to.
        if (i == ImagePool.capacity) allocations = fake.allocations;
    }
    try testing.expectEqual(allocations, fake.allocations);

    // That took one more of each than what is in use. Hiding the surface gives
    // them back, and keeps the texture and its data, which wasn't uploaded yet.
    const blocks = &driver.device.memory_pool.blocks;
    try testing.expectEqual(2, blocks.get(.texture).items.len);
    try testing.expectEqual(2, blocks.get(.staging).items.len);
    ctx.releaseFrameResources();
    try testing.expectEqual(1, blocks.get(.texture).items.len);
    try testing.expectEqual(1, blocks.get(.staging).items.len);

    texture.deinit();
    ctx.releaseFrameResources();
    ctx.destroy();
    driver.stop();
    try driver.deinit();
}

test "a surface that goes quiet keeps at most one spare block of each kind" {
    var driver: fake.Driver = undefined;
    try driver.init();
    errdefer driver.abort();
    try driver.start();
    const ctx: *Context = try .create(testing.allocator, &driver.device, null);
    driver.device.max_image_size = 4096;
    var api: Vulkan = .{
        .device = &driver.device,
        .ctx = ctx,
        .blending = .native,
        .width = 10,
        .height = 10,
    };

    const width = 4096;
    const height = MemoryPool.block_size / width + 1;
    const data = try testing.allocator.alloc(u8, width * height);
    defer testing.allocator.free(data);
    @memset(data, 0);
    fake.image_size = data.len;
    const opts: Texture.Options = .{ .ctx = ctx, .format = .r8_unorm };
    const blocks = &driver.device.memory_pool.blocks;

    for ([_]enum { wake, hide }{ .wake, .hide }, 0..) |next, i| {
        // Show three large images and remove them.
        var textures: [3]Texture = undefined;
        for (&textures) |*texture| texture.* = try .init(opts, width, height, data);
        const recording = try testSubmit(ctx, false);
        for (textures) |texture| texture.deinit();
        fake.complete(i + 1);
        recording.presented.waitUncancelable(testing.io);
        ctx.collect();
        for ([_]MemoryPool.Kind{ .texture, .staging }) |kind| {
            try testing.expectEqual(1, blocks.get(kind).items.len);
        }

        switch (next) {
            // The next wake releases them, even if it has nothing to draw,
            // but not while a video could still need them.
            .wake => {
                api.drawFrameStart();
                for ([_]MemoryPool.Kind{ .texture, .staging }) |kind| {
                    const kept = blocks.get(kind).items;
                    try testing.expectEqual(1, kept.len);
                    kept[0].freed = kept[0].freed.subDuration(MemoryPool.max_spare_age);
                }
                api.drawFrameStart();
            },
            .hide => ctx.releaseFrameResources(),
        }
        for ([_]MemoryPool.Kind{ .texture, .staging }) |kind| {
            try testing.expectEqual(0, blocks.get(kind).items.len);
        }
    }

    ctx.releaseFrameResources();
    ctx.destroy();
    driver.stop();
    try driver.deinit();
}

test "a video with text that changes doesn't allocate memory for every picture" {
    var driver: fake.Driver = undefined;
    try driver.init();
    errdefer driver.abort();
    fake.complete(std.math.maxInt(u64));
    try driver.start();
    const ctx: *Context = try .create(testing.allocator, &driver.device, null);
    driver.device.max_image_size = 4096;

    const width = 4096;
    const height = MemoryPool.block_size / width + 1;
    const data = try testing.allocator.alloc(u8, width * height);
    defer testing.allocator.free(data);
    @memset(data, 0);
    const opts: Texture.Options = .{ .ctx = ctx, .format = .r8_unorm };

    // The glyphs are in a small texture, which stays.
    const atlas: Texture = try .init(opts, 2, 2, "abcd");
    fake.image_size = data.len;
    var texture: Texture = try .init(opts, width, height, data);
    var allocations: usize = undefined;
    for (0..10) |i| {
        // The last frame is complete, so this leaves large blocks that are
        // empty when the glyphs need a small one.
        const next: Texture = try .init(opts, width, height, data);
        texture.deinit();
        texture = next;
        try atlas.replaceRegion(0, 0, 2, 2, "abcd");
        try testFrame(ctx, false);
        ctx.collect();
        // Up to here every frame also made an image to draw to.
        if (i == ImagePool.capacity) allocations = fake.allocations;
    }
    try testing.expectEqual(allocations, fake.allocations);

    texture.deinit();
    atlas.deinit();
    ctx.releaseFrameResources();
    ctx.destroy();
    driver.stop();
    try driver.deinit();
}

test "writing to a texture before it's uploaded" {
    var driver: fake.Driver = undefined;
    try driver.init();
    const ctx: *Context = try .create(testing.allocator, &driver.device, null);

    const texture: Texture = try .init(.{ .ctx = ctx, .format = .r8_unorm }, 2, 2, "abcd");
    const other: Texture = try .init(.{ .ctx = ctx, .format = .r8_unorm }, 2, 2, "efgh");
    const copies = &ctx.uploads.copies;
    try testing.expectEqual(2, copies.items.len);

    // Copies to a texture stay in order, because they can overlap.
    try testing.expect(!copies.items[0].ordered);
    try testing.expect(!copies.items[1].ordered);
    try texture.replaceRegion(0, 1, 2, 1, "ij");
    try testing.expectEqual(3, copies.items.len);
    try testing.expect(copies.items[2].ordered);
    try testing.expectEqualStrings("ij", copies.items[2].staging.data()[0..2]);

    // Only what is completely written again is replaced.
    const resources = ctx.resources;
    for (0..3) |_| try texture.replaceRegion(0, 1, 2, 1, "kl");
    try testing.expectEqual(3, copies.items.len);
    try testing.expectEqualStrings("kl", copies.items[2].staging.data()[0..2]);
    try testing.expectEqual(resources, ctx.resources);
    try texture.replaceRegion(0, 0, 2, 2, "mnop");
    try testing.expectEqual(2, copies.items.len);
    try testing.expectEqual(other.image, copies.items[0].image);
    try testing.expectEqualStrings("mnop", copies.items[1].staging.data()[0..4]);
    try testing.expectEqual(resources - 1, ctx.resources);

    // Nothing refers to a texture that is gone.
    texture.deinit();
    try testing.expectEqual(1, copies.items.len);
    try testing.expectEqual(other.image, copies.items[0].image);
    try testing.expectEqual(1, ctx.uploads.textures.count());
    // The other texture and its data.
    try testing.expectEqual(2, ctx.resources);

    other.deinit();
    ctx.destroy();
    try driver.deinit();
}

test "a texture that can't be created leaves nothing behind" {
    var driver: fake.Driver = undefined;
    try driver.init();
    const ctx: *Context = try .create(testing.allocator, &driver.device, null);
    const objects = fake.liveObjects();

    // An image, its memory, its view, and a buffer with memory for the data.
    const opts: Texture.Options = .{ .ctx = ctx, .format = .r8_unorm };
    for (0..5) |n| {
        fake.fail_after = n;
        try testing.expectError(error.VulkanFailed, Texture.init(opts, 2, 2, "abcd"));
        try testing.expectEqual(0, ctx.resources);
        try testing.expectEqual(0, ctx.uploads.textures.count());

        // Only blocks of memory may stay.
        driver.device.memory_pool.deinit();
        driver.device.memory_pool = .{ .device = &driver.device };
        try testing.expectEqual(objects, fake.liveObjects());
    }
    fake.fail_after = null;
    const texture: Texture = try .init(opts, 2, 2, "abcd");
    texture.deinit();

    const large = driver.device.max_image_size + 1;
    try testing.expectError(error.UnsupportedSize, Texture.init(opts, large, 1, null));

    ctx.destroy();
    try driver.deinit();
}
