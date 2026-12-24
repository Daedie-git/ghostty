//! The images that a surface draws its frames to and exports as DMA-BUFs.
//!
//! A frame that is done on the GPU isn't done with its image: the apprt reads
//! the image for as long as it shows the frame, and it may keep more than one
//! frame. So whoever has the frame holds a `Lease` on the image, and only
//! images without one are drawn to again. If all are taken there is nothing to
//! draw to, and we wake up the render thread when one is released.
//!
//! We rely on the apprt to keep a frame until the GPU has finished reading
//! it. With GTK that can depend on the compositor, because GTK passes our
//! images on to it, and releases them when the compositor says that it's done
//! with them. A compositor may say so while its GPU work is still running if
//! that work has an implicit fence. In that case we also wake up the render
//! thread when any released image becomes writable (see `Fences`),
//! but NVIDIA's driver doesn't attach any, so there we depend on the
//! compositor to wait. What we can do is take the image that was released the
//! longest time ago.
//!
//! Everything here must be called with the renderer's draw mutex held, except
//! for the release of a lease, which can happen on any thread and at any
//! time, even after the pool and the device are gone.
const ImagePool = @This();

const std = @import("std");
const posix = std.posix;
const fdpkg = @import("../../lib/compat/fd.zig");
const Allocator = std.mem.Allocator;
const vk = @import("vulkan");
const global = @import("../../global.zig");
const xev = global.xev;
const Device = @import("Device.zig");
const Dmabuf = @import("../Dmabuf.zig");

const log = std.log.scoped(.vulkan);

/// The most images that a surface can have, including those of an earlier
/// size that are still in use. We need one for each frame that we draw and
/// one that waits to be shown.
///
/// This must be more than what the apprt keeps while it waits for a new
/// frame, or we would never draw again. GTK keeps two, so with only two
/// images a surface freezes. It doesn't with three.
pub const capacity = 6;

device: *Device,

/// Used for the leases, which may be freed on any thread.
alloc: Allocator,
entries: [capacity]?Entry = @splat(null),
waiter: *Waiter,
watching: bool = false,

const Entry = struct {
    lease: *Lease,

    /// Null if the image was destroyed while it was leased. The entry then
    /// only counts the memory that the lease still keeps in use.
    image: ?Image,

    fn deinit(self: Entry, vkd: vk.DeviceProxy) void {
        if (self.image) |image| image.deinit(vkd);
        self.lease.unref();
    }
};

/// Wakes up the render thread when an image is released that it waits for.
/// The leases share this with the pool because they can outlive it.
const Waiter = struct {
    alloc: Allocator,

    /// The pool has a reference, and so does every lease.
    refs: std.atomic.Value(u8) = .init(1),

    /// Protects the fields below.
    mutex: std.Io.Mutex = .init,

    /// Null once the pool is gone.
    wakeup: ?*xev.Async,
    /// Dimensions of the image the renderer is waiting for.
    waiting: ?[2]u32 = null,

    fn ref(self: *Waiter) void {
        _ = self.refs.fetchAdd(1, .monotonic);
    }

    fn unref(self: *Waiter) void {
        if (self.refs.fetchSub(1, .acq_rel) == 1) self.alloc.destroy(self);
    }

    fn stillWaiting(self: *Waiter, width: u32, height: u32) bool {
        const io = global.io();
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        const size = self.waiting orelse return false;
        return size[0] == width and size[1] == height;
    }

    fn setWaiting(self: *Waiter, waiting: ?[2]u32) void {
        const io = global.io();
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        self.waiting = waiting;
    }

    fn wake(self: *Waiter) void {
        const io = global.io();
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        if (self.waiting == null) return;
        self.waiting = null;
        const wakeup = self.wakeup orelse return;
        wakeup.notify() catch |err|
            log.warn("failed to wake up renderer err={}", .{err});
    }

    fn close(self: *Waiter) void {
        const io = global.io();
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        self.wakeup = null;
    }
};

/// One thread per device, started only if we actually have to wait for a
/// fence. We need POLLOUT, not a read on the renderer's event loop. Never
/// wait on the graphics queue: that would stall every surface on the device.
pub const Fences = struct {
    mutex: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    thread: ?std.Thread = null,
    interrupt: posix.fd_t = undefined,
    polling: bool = false,
    editors: usize = 0,
    stopping: bool = false,

    /// The first fd is the interrupt pipe. For every other fd we borrow
    /// both it and its waiter until the pool calls remove.
    fds: std.ArrayList(posix.pollfd) = .empty,
    waiters: std.ArrayList(*Waiter) = .empty,

    pub fn deinit(self: *Fences, alloc: Allocator) void {
        self.stop();
        std.debug.assert(self.waiters.items.len == 0);
        self.fds.deinit(alloc);
        self.waiters.deinit(alloc);
    }

    /// A failed test can still have outstanding watches when it unwinds.
    pub fn stop(self: *Fences) void {
        const thread = self.thread orelse return;
        self.lock();
        self.stopping = true;
        self.unlock();
        thread.join();
        self.thread = null;
        fdpkg.close(self.fds.items[0].fd);
        fdpkg.close(self.interrupt);
    }

    fn add(self: *Fences, alloc: Allocator, waiter: *Waiter, images: []const posix.fd_t) !void {
        self.lock();
        defer self.unlock();
        if (self.stopping) return error.SystemResources;
        try self.fds.ensureUnusedCapacity(alloc, images.len + 1);
        try self.waiters.ensureUnusedCapacity(alloc, images.len);
        if (self.thread == null) {
            const pipe = fdpkg.pipe2(.{ .CLOEXEC = true }) catch return error.SystemResources;
            errdefer for (pipe) |end| fdpkg.close(end);
            self.thread = std.Thread.spawn(.{}, run, .{self}) catch return error.SystemResources;
            self.interrupt = pipe[1];
            self.fds.appendAssumeCapacity(.{ .fd = pipe[0], .events = posix.POLL.IN, .revents = 0 });
        }
        for (images) |image| {
            self.fds.appendAssumeCapacity(.{ .fd = image, .events = posix.POLL.OUT, .revents = 0 });
            self.waiters.appendAssumeCapacity(waiter);
        }
    }

    fn remove(self: *Fences, waiter: *Waiter) void {
        self.lock();
        defer self.unlock();
        var i = self.waiters.items.len;
        while (i > 0) {
            i -= 1;
            if (self.waiters.items[i] == waiter) self.removeAt(i);
        }
    }

    fn removeAt(self: *Fences, i: usize) void {
        _ = self.waiters.swapRemove(i);
        _ = self.fds.swapRemove(i + 1);
    }

    /// Interrupt poll before changing its array or closing a borrowed fd.
    /// A single byte suffices even if several pools change at once.
    fn lock(self: *Fences) void {
        const io = global.io();
        self.mutex.lockUncancelable(io);
        if (!self.polling) return;
        self.editors += 1;
        if (self.editors == 1) {
            while (true) switch (posix.errno(posix.system.write(self.interrupt, "x", 1))) {
                .SUCCESS => break,
                .INTR => continue,
                else => unreachable,
            };
        }
        while (self.polling) self.cond.waitUncancelable(io, &self.mutex);
        self.editors -= 1;
    }

    fn unlock(self: *Fences) void {
        const io = global.io();
        self.cond.broadcast(io);
        self.mutex.unlock(io);
    }

    fn run(self: *Fences) void {
        const io = global.io();
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        while (true) {
            while (self.editors != 0) self.cond.waitUncancelable(io, &self.mutex);
            if (self.stopping) return;
            self.polling = true;
            self.mutex.unlock(io);
            _ = posix.poll(self.fds.items, -1) catch |err| {
                log.warn("failed to poll DMA-BUF fences err={}", .{err});
                self.mutex.lockUncancelable(io);
                self.polling = false;
                self.stopping = true;
                for (self.waiters.items) |waiter| waiter.wake();
                self.cond.broadcast(io);
                return;
            };
            self.mutex.lockUncancelable(io);
            self.polling = false;
            if (self.editors != 0) {
                var byte: [1]u8 = undefined;
                while (true) switch (posix.errno(posix.system.read(self.fds.items[0].fd, &byte, 1))) {
                    .SUCCESS => break,
                    .INTR => continue,
                    else => unreachable,
                };
                self.cond.broadcast(io);
            }
            var i = self.waiters.items.len;
            while (i > 0) {
                i -= 1;
                if (self.fds.items[i + 1].revents == 0) continue;
                self.waiters.items[i].wake();
                self.removeAt(i);
            }
        }
    }
};

/// Keeps an image from being drawn to. There is one for every image, and it's
/// all that the release of a frame touches.
const Lease = struct {
    waiter: *Waiter,

    /// One reference is the pool's. The other, if there is one, belongs to
    /// the frame that has the image.
    refs: std.atomic.Value(u8) = .init(1),

    /// When the last frame released this, compared to other leases. Only
    /// valid while no frame has it.
    released: u64 = 0,

    /// The number of releases of any lease.
    var release_count: std.atomic.Value(u64) = .init(0);

    fn unref(self: *Lease) void {
        if (self.refs.fetchSub(1, .acq_rel) > 1) return;
        const waiter = self.waiter;
        waiter.alloc.destroy(self);
        waiter.unref();
    }

    fn isHeld(self: *const Lease) bool {
        return self.refs.load(.acquire) > 1;
    }

    fn release(context: *anyopaque) void {
        const self: *Lease = @ptrCast(@alignCast(context));
        const waiter = self.waiter;
        waiter.ref();
        defer waiter.unref();

        self.released = release_count.fetchAdd(1, .monotonic);
        self.unref();
        waiter.wake();
    }
};

/// An image that can be drawn to.
pub const Leased = struct {
    /// The frame to export once the image is drawn. This holds the lease, so
    /// it must be released even if the frame is never finished.
    dmabuf: Dmabuf,

    /// These stay valid for as long as the lease is held, unless the pool is
    /// cleared.
    image: vk.Image,
    views: [Device.target_formats.len]vk.ImageView,
};

pub const Error = error{
    /// All images are in use. The render thread is woken up when one is
    /// released.
    Busy,
} || Image.InitError || Image.StatusError || DupError;

/// `wakeup` is the render thread's. It must stay valid until `deinit`.
pub fn init(alloc: Allocator, device: *Device, wakeup: ?*xev.Async) !ImagePool {
    const waiter = try alloc.create(Waiter);
    waiter.* = .{ .alloc = alloc, .wakeup = wakeup };
    return .{ .alloc = alloc, .device = device, .waiter = waiter };
}

/// Destroy the images that nothing uses, and stop waiting for one.
pub fn trim(self: *ImagePool) void {
    self.stopWatching();
    self.waiter.setWaiting(null);
    for (&self.entries) |*slot| {
        const entry = slot.* orelse continue;
        if (entry.lease.isHeld()) continue;
        entry.deinit(self.device.vkd);
        slot.* = null;
    }
}

/// Destroy all images. No frame that draws to one may be in flight, but
/// finished frames can still be in use, and stay valid.
pub fn clear(self: *ImagePool) void {
    self.trim();
    for (&self.entries) |*slot| {
        const entry = if (slot.*) |*v| v else continue;
        if (entry.image) |image| image.deinit(self.device.vkd);
        entry.image = null;
    }
}

/// Like `clear`, but the pool can't be used afterwards.
pub fn deinit(self: *ImagePool) void {
    self.stopWatching();
    for (self.entries) |slot| {
        if (slot) |entry| entry.deinit(self.device.vkd);
    }
    self.waiter.close();
    self.waiter.unref();
    self.* = undefined;
}

fn stopWatching(self: *ImagePool) void {
    if (!self.watching) return;
    self.device.fences.remove(self.waiter);
    self.watching = false;
}

/// Get an image of the given size that nothing uses. If there are more, this
/// is the least recently released one.
pub fn acquire(self: *ImagePool, width: u32, height: u32) Error!Leased {
    // More terminal output doesn't make an image available. Keep the
    // watch armed until a release, a fence signal or a resize.
    if (self.watching) {
        if (self.waiter.stillWaiting(width, height)) return error.Busy;
        self.stopWatching();
        self.waiter.setWaiting(null);
    }
    return self.tryAcquire(width, height, false) catch |err| {
        if (err != error.Busy) return err;

        // An image that we saw in use may have been released since. Look again
        // now that we're told about it.
        self.waiter.setWaiting(.{ width, height });
        const leased = self.tryAcquire(width, height, true) catch |again| {
            if (again != error.Busy) self.waiter.setWaiting(null);
            return again;
        };
        self.waiter.setWaiting(null);
        return leased;
    };
}

fn tryAcquire(self: *ImagePool, width: u32, height: u32, watch: bool) Error!Leased {
    const vkd = self.device.vkd;
    var available: ?*?Entry = null;
    var reading: [capacity]posix.fd_t = undefined;
    var count_reading: usize = 0;
    var empty: ?*?Entry = null;
    for (&self.entries) |*slot| {
        const entry = if (slot.*) |*v| v else {
            if (empty == null) empty = slot;
            continue;
        };
        if (entry.lease.isHeld()) continue;

        const usable = candidate: {
            const image = entry.image orelse break :candidate false;
            if (image.width != width or image.height != height) break :candidate false;
            break :candidate switch (try image.status()) {
                .idle => true,
                .reading => {
                    reading[count_reading] = image.fd;
                    count_reading += 1;
                    continue;
                },
                .broken => false,
            };
        };
        if (!usable) {
            entry.deinit(vkd);
            slot.* = null;
            if (empty == null) empty = slot;
            continue;
        }

        if (available) |best| {
            if (entry.lease.released > best.*.?.lease.released) continue;
        }
        available = slot;
    }

    // POLLOUT is level-triggered: a fence that signals between status()
    // and add() will still wake us. Lease releases use the same waiter.
    if (watch and available == null and empty == null and count_reading > 0) {
        try self.device.fences.add(self.device.alloc, self.waiter, reading[0..count_reading]);
        self.watching = true;
    }

    const entry = if (available) |slot| &slot.*.? else entry: {
        const slot = empty orelse return error.Busy;
        const lease = try self.alloc.create(Lease);
        errdefer self.alloc.destroy(lease);
        lease.* = .{ .waiter = self.waiter };
        const image: Image = try .init(self.device, width, height);
        self.waiter.ref();
        slot.* = .{ .lease = lease, .image = image };
        log.debug("created export image {d}x{d} modifier=0x{x} count={d}", .{
            width,
            height,
            image.modifier,
            self.count(),
        });
        break :entry &slot.*.?;
    };

    const image = &entry.image.?;
    const planes = try image.dupPlanes();
    _ = entry.lease.refs.fetchAdd(1, .monotonic);
    return .{
        .dmabuf = .{
            .width = width,
            .height = height,
            .fourcc = Device.drm_format,
            .modifier = image.modifier,
            .premultiplied = true,
            .planes = planes,
            .release = .{ .context = entry.lease, .func = &Lease.release },
        },
        .image = image.image,
        .views = image.views,
    };
}

/// The number of images that exist, or that were destroyed but not released.
fn count(self: *const ImagePool) usize {
    var n: usize = 0;
    for (self.entries) |slot| n += @intFromBool(slot != null);
    return n;
}

const DupError = error{FdLimitReached};

const Image = struct {
    width: u32,
    height: u32,
    image: vk.Image,
    memory: vk.DeviceMemory,

    /// A view for each of `Device.target_formats`.
    views: [Device.target_formats.len]vk.ImageView,

    /// Our own reference to the DMA-BUF. Frames get duplicates of it, so
    /// that nothing that can fail is left to do once a frame is drawn.
    fd: posix.fd_t,
    modifier: u64,

    /// Where each plane is in the DMA-BUF. The fds are not set.
    planes: Dmabuf.Planes,

    const InitError = error{
        /// No shared modifier supports images of this size.
        UnsupportedSize,
        NoMemoryType,
        BadLayout,
    } || Allocator.Error ||
        vk.DeviceProxy.CreateImageError ||
        vk.DeviceProxy.CreateImageViewError ||
        vk.DeviceProxy.AllocateMemoryError ||
        vk.DeviceProxy.BindImageMemoryError ||
        vk.DeviceProxy.GetMemoryFdKHRError ||
        vk.DeviceProxy.GetImageDrmFormatModifierPropertiesEXTError;

    fn init(device: *Device, width: u32, height: u32) InitError!Image {
        const vkd = device.vkd;

        // Let the driver choose the best modifier for this size.
        const modifiers = try device.alloc.alloc(u64, device.modifiers.len);
        defer device.alloc.free(modifiers);
        var modifiers_len: u32 = 0;
        for (device.modifiers) |m| {
            if (width > m.max_extent.width or height > m.max_extent.height) continue;
            modifiers[modifiers_len] = m.modifier;
            modifiers_len += 1;
        }
        if (modifiers_len == 0) return error.UnsupportedSize;

        // This must match what `Device` checks the modifiers for.
        const formats: vk.ImageFormatListCreateInfo = .{
            .view_format_count = Device.target_formats.len,
            .p_view_formats = &Device.target_formats,
        };
        const external: vk.ExternalMemoryImageCreateInfo = .{
            .p_next = &formats,
            .handle_types = .{ .dma_buf_ext = true },
        };
        const image = try vkd.createImage(&.{
            .p_next = &vk.ImageDrmFormatModifierListCreateInfoEXT{
                .p_next = &external,
                .drm_format_modifier_count = modifiers_len,
                .p_drm_format_modifiers = modifiers.ptr,
            },
            .flags = .{ .mutable_format = true },
            .image_type = .@"2d",
            .format = .r8g8b8a8_unorm,
            .extent = .{ .width = width, .height = height, .depth = 1 },
            .mip_levels = 1,
            .array_layers = 1,
            .samples = .{ .@"1" = true },
            .tiling = .drm_format_modifier_ext,
            .usage = .{ .color_attachment = true },
            .sharing_mode = .exclusive,
            .initial_layout = .undefined,
        }, null);
        errdefer vkd.destroyImage(image, null);

        const dedicated: vk.MemoryDedicatedAllocateInfo = .{ .image = image };
        const memory = try device.allocate(
            vkd.getImageMemoryRequirements(image),
            .{},
            .{ .device_local = true },
            &vk.ExportMemoryAllocateInfo{
                .p_next = &dedicated,
                .handle_types = .{ .dma_buf_ext = true },
            },
        );
        errdefer vkd.freeMemory(memory, null);
        try vkd.bindImageMemory(image, memory, 0);

        const views = try createViews(vkd, image);
        errdefer for (views) |view| vkd.destroyImageView(view, null);

        const modifier, const planes = try layout(device, image);
        const fd = try vkd.getMemoryFdKHR(&.{
            .memory = memory,
            .handle_type = .{ .dma_buf_ext = true },
        });
        errdefer comptime unreachable;

        return .{
            .width = width,
            .height = height,
            .image = image,
            .memory = memory,
            .views = views,
            .fd = fd,
            .modifier = modifier,
            .planes = planes,
        };
    }

    fn deinit(self: Image, vkd: vk.DeviceProxy) void {
        _ = posix.system.close(self.fd);
        for (self.views) |view| vkd.destroyImageView(view, null);
        vkd.destroyImage(self.image, null);
        vkd.freeMemory(self.memory, null);
    }

    /// The modifier that the driver chose, and what it means for this image.
    fn layout(device: *Device, image: vk.Image) !struct { u64, Dmabuf.Planes } {
        var props: vk.ImageDrmFormatModifierPropertiesEXT = .{ .drm_format_modifier = 0 };
        try device.vkd.getImageDrmFormatModifierPropertiesEXT(image, &props);
        const modifier = for (device.modifiers) |m| {
            if (m.modifier == props.drm_format_modifier) break m;
        } else return error.BadLayout;

        const aspects = [Dmabuf.max_planes]vk.ImageAspectFlags{
            .{ .memory_plane_0_ext = true },
            .{ .memory_plane_1_ext = true },
            .{ .memory_plane_2_ext = true },
            .{ .memory_plane_3_ext = true },
        };
        var planes: Dmabuf.Planes = .{ .count = @intCast(modifier.planes) };
        for (aspects[0..planes.count], 0..) |aspect, i| {
            const plane = device.vkd.getImageSubresourceLayout(image, &.{
                .aspect_mask = aspect,
                .mip_level = 0,
                .array_layer = 0,
            });
            planes.offsets[i] = std.math.cast(c_int, plane.offset) orelse return error.BadLayout;
            planes.strides[i] = std.math.cast(c_int, plane.row_pitch) orelse return error.BadLayout;
        }

        return .{ modifier.modifier, planes };
    }

    /// The planes with an fd for each, which the caller owns. All planes are
    /// in the same DMA-BUF.
    fn dupPlanes(self: *const Image) DupError!Dmabuf.Planes {
        var planes = self.planes;
        planes.count = 0;
        errdefer planes.deinit();
        for (0..self.planes.count) |i| {
            const rc = posix.system.fcntl(self.fd, posix.F.DUPFD_CLOEXEC, @as(c_int, 0));
            if (posix.errno(rc) != .SUCCESS) return error.FdLimitReached;
            planes.fds[i] = @intCast(rc);
            planes.count += 1;
        }
        return planes;
    }

    const StatusError = error{
        /// The kernel ran out of memory, so we don't know.
        SystemResources,
    };

    /// Whether GPU work with an implicit fence still reads the image.
    /// Mesa's drivers attach those, so a compositor can release an image
    /// before it's done with it. NVIDIA's driver doesn't, and then an image
    /// is always idle here.
    ///
    /// We don't let our GPU work wait for that fence, because all surfaces
    /// share our queue.
    fn status(self: *const Image) StatusError!enum { idle, reading, broken } {
        var fds = [_]posix.pollfd{.{
            .fd = self.fd,
            .events = posix.POLL.OUT,
            .revents = 0,
        }};
        const n = posix.poll(&fds, 0) catch return error.SystemResources;
        if (n == 0) return .reading;
        return if (fds[0].revents == posix.POLL.OUT) .idle else .broken;
    }
};

/// Create a view of the image for each of `Device.target_formats`.
pub fn createViews(
    vkd: vk.DeviceProxy,
    image: vk.Image,
) vk.DeviceProxy.CreateImageViewError![Device.target_formats.len]vk.ImageView {
    var views: [Device.target_formats.len]vk.ImageView = undefined;
    var len: usize = 0;
    errdefer for (views[0..len]) |view| vkd.destroyImageView(view, null);
    for (Device.target_formats, &views) |format, *view| {
        view.* = try vkd.createImageView(&.{
            .image = image,
            .view_type = .@"2d",
            .format = format,
            .components = .{
                .r = .identity,
                .g = .identity,
                .b = .identity,
                .a = .identity,
            },
            .subresource_range = color_range,
        }, null);
        len += 1;
    }
    return views;
}

/// All of a plain color image.
pub const color_range: vk.ImageSubresourceRange = .{
    .aspect_mask = .{ .color = true },
    .base_mip_level = 0,
    .level_count = 1,
    .base_array_layer = 0,
    .layer_count = 1,
};

const testing = std.testing;
const fake = @import("fake.zig");

test "a released image is used again" {
    var driver: fake.Driver = undefined;
    try driver.init();
    var pool: ImagePool = try .init(testing.allocator, &driver.device, null);

    const first = try pool.acquire(10, 10);
    try testing.expectEqual(2, first.dmabuf.planes.count);
    try testing.expect(first.dmabuf.planes.fds[0] != first.dmabuf.planes.fds[1]);
    const second = try pool.acquire(10, 10);
    try testing.expect(first.image != second.image);

    first.dmabuf.deinit();
    const third = try pool.acquire(10, 10);
    try testing.expectEqual(first.image, third.image);
    try testing.expectEqual(2, pool.count());

    second.dmabuf.deinit();
    third.dmabuf.deinit();
    pool.deinit();
    try driver.deinit();
}

test "the least recently released image is used first" {
    var driver: fake.Driver = undefined;
    try driver.init();
    var pool: ImagePool = try .init(testing.allocator, &driver.device, null);

    var leased: [3]Leased = undefined;
    for (&leased) |*v| v.* = try pool.acquire(10, 10);
    const order = [_]usize{ 2, 0, 1 };
    for (order) |i| leased[i].dmabuf.deinit();
    for (order) |i| {
        const next = try pool.acquire(10, 10);
        try testing.expectEqual(leased[i].image, next.image);
        leased[i] = next;
    }

    for (leased) |v| v.dmabuf.deinit();
    pool.deinit();
    try driver.deinit();
}

test "acquire fails when all images are in use" {
    var driver: fake.Driver = undefined;
    try driver.init();
    var pool: ImagePool = try .init(testing.allocator, &driver.device, null);

    var leased: [capacity]Leased = undefined;
    for (&leased) |*v| v.* = try pool.acquire(10, 10);
    try testing.expectError(error.Busy, pool.acquire(10, 10));
    // Not for another size either.
    try testing.expectError(error.Busy, pool.acquire(20, 20));

    leased[3].dmabuf.deinit();
    const again = try pool.acquire(10, 10);
    try testing.expectEqual(leased[3].image, again.image);
    leased[3] = again;

    for (leased) |v| v.dmabuf.deinit();
    pool.deinit();
    try driver.deinit();
}

test "images of another size count until they are released" {
    var driver: fake.Driver = undefined;
    try driver.init();
    var pool: ImagePool = try .init(testing.allocator, &driver.device, null);

    var old: [capacity - 1]Leased = undefined;
    for (&old) |*v| v.* = try pool.acquire(10, 10);
    const new = try pool.acquire(20, 20);
    try testing.expectError(error.Busy, pool.acquire(20, 20));

    // The images that are released are destroyed, and not drawn to again.
    for (old) |v| v.dmabuf.deinit();
    const newer = try pool.acquire(20, 20);
    try testing.expect(new.image != newer.image);
    try testing.expectEqual(2, pool.count());

    new.dmabuf.deinit();
    newer.dmabuf.deinit();
    pool.deinit();
    try driver.deinit();
}

test "clear destroys images but still counts the ones in use" {
    var driver: fake.Driver = undefined;
    try driver.init();
    var pool: ImagePool = try .init(testing.allocator, &driver.device, null);

    var leased: [capacity]Leased = undefined;
    for (&leased) |*v| v.* = try pool.acquire(10, 10);
    leased[0].dmabuf.deinit();
    pool.clear();
    try testing.expectEqual(0, fake.liveObjects());
    try testing.expectEqual(capacity - 1, pool.count());

    leased[0] = try pool.acquire(10, 10);
    try testing.expectError(error.Busy, pool.acquire(10, 10));

    for (leased) |v| v.dmabuf.deinit();
    pool.deinit();
    try driver.deinit();
}

test "an image can be released after the pool is gone" {
    var driver: fake.Driver = undefined;
    try driver.init();
    var pool: ImagePool = try .init(testing.allocator, &driver.device, null);

    const leased = try pool.acquire(10, 10);
    pool.deinit();
    try testing.expectEqual(0, fake.liveObjects());

    const thread = try std.Thread.spawn(.{}, Dmabuf.deinit, .{leased.dmabuf});
    thread.join();
    try driver.deinit();
}

test "a released image that is still being read isn't used" {
    var driver: fake.Driver = undefined;
    try driver.init();
    var pool: ImagePool = try .init(testing.allocator, &driver.device, null);

    const first = try pool.acquire(10, 10);
    first.dmabuf.deinit();
    fake.setImageBusy(0, true);
    const second = try pool.acquire(10, 10);
    try testing.expect(first.image != second.image);

    fake.setImageBusy(0, false);
    const third = try pool.acquire(10, 10);
    try testing.expectEqual(first.image, third.image);

    second.dmabuf.deinit();
    third.dmabuf.deinit();
    pool.deinit();
    try driver.deinit();
}

test "any writable image wakes the renderer, even if an older fence never signals" {
    if (comptime xev.dynamic) try xev.detect();
    var loop: xev.Loop = try .init(.{});
    defer loop.deinit();
    var wakeup: xev.Async = try .init();
    defer wakeup.deinit();
    var completion: xev.Completion = .{};
    wakeup.wait(&loop, &completion, void, null, struct {
        fn f(_: ?*void, _: *xev.Loop, _: *xev.Completion, r: xev.Async.WaitError!void) xev.CallbackAction {
            r catch unreachable;
            return .disarm;
        }
    }.f);
    var driver: fake.Driver = undefined;
    try driver.init();
    errdefer driver.abort();
    var pool: ImagePool = try .init(testing.allocator, &driver.device, &wakeup);
    var leased: [capacity]Leased = undefined;
    for (&leased) |*v| v.* = try pool.acquire(10, 10);
    for (0..2) |i| {
        fake.setImageBusy(i, true);
        leased[i].dmabuf.deinit();
    }
    try testing.expectError(error.Busy, pool.acquire(10, 10));
    // New output arrives while we still wait for both images.
    try testing.expectError(error.Busy, pool.acquire(10, 10));
    fake.setImageBusy(1, false);
    try loop.run(.until_done);
    const next = try pool.acquire(10, 10);
    try testing.expectEqual(leased[1].image, next.image);
    next.dmabuf.deinit();
    for (leased[2..]) |v| v.dmabuf.deinit();
    pool.deinit();
    try driver.deinit();
}

test "resize, hide and close cancel a pending fence" {
    for (0..3) |action| {
        var driver: fake.Driver = undefined;
        try driver.init();
        errdefer driver.abort();
        var pool: ImagePool = try .init(testing.allocator, &driver.device, null);
        var leased: [capacity]Leased = undefined;
        for (&leased) |*v| v.* = try pool.acquire(10, 10);
        fake.setImageBusy(0, true);
        leased[0].dmabuf.deinit();
        try testing.expectError(error.Busy, pool.acquire(10, 10));
        switch (action) {
            0 => (try pool.acquire(20, 20)).dmabuf.deinit(),
            1 => pool.clear(),
            else => {},
        }
        pool.deinit();
        for (leased[1..]) |v| v.dmabuf.deinit();
        try driver.deinit();
    }
}

test "releasing an image wakes up a renderer that waits for one" {
    if (comptime xev.dynamic) try xev.detect();
    var loop: xev.Loop = try .init(.{});
    defer loop.deinit();
    var wakeup: xev.Async = try .init();
    defer wakeup.deinit();
    var wakeups: usize = 0;
    var completion: xev.Completion = .{};
    wakeup.wait(&loop, &completion, usize, &wakeups, struct {
        fn f(
            v: ?*usize,
            _: *xev.Loop,
            _: *xev.Completion,
            r: xev.Async.WaitError!void,
        ) xev.CallbackAction {
            r catch unreachable;
            v.?.* += 1;
            return .rearm;
        }
    }.f);

    var driver: fake.Driver = undefined;
    try driver.init();
    var pool: ImagePool = try .init(testing.allocator, &driver.device, &wakeup);
    var leased: [capacity]Leased = undefined;
    for (&leased) |*v| v.* = try pool.acquire(10, 10);

    // Nothing waits for this one.
    leased[0].dmabuf.deinit();
    try loop.run(.no_wait);
    try testing.expectEqual(0, wakeups);

    // Only the first release after that matters.
    leased[0] = try pool.acquire(10, 10);
    try testing.expectError(error.Busy, pool.acquire(10, 10));
    leased[0].dmabuf.deinit();
    try loop.run(.no_wait);
    try testing.expectEqual(1, wakeups);
    leased[1].dmabuf.deinit();
    try loop.run(.no_wait);
    try testing.expectEqual(1, wakeups);

    // A renderer that is hidden doesn't wait anymore.
    leased[0] = try pool.acquire(10, 10);
    leased[1] = try pool.acquire(10, 10);
    try testing.expectError(error.Busy, pool.acquire(10, 10));
    pool.clear();
    leased[0].dmabuf.deinit();
    leased[1].dmabuf.deinit();
    try loop.run(.no_wait);
    try testing.expectEqual(1, wakeups);

    // The renderer may be gone by the time that the image is released.
    leased[0] = try pool.acquire(10, 10);
    leased[1] = try pool.acquire(10, 10);
    try testing.expectError(error.Busy, pool.acquire(10, 10));
    pool.deinit();
    for (leased) |v| v.dmabuf.deinit();
    try loop.run(.no_wait);
    try testing.expectEqual(1, wakeups);

    try driver.deinit();
}

test "a broken image makes room for another one" {
    var driver: fake.Driver = undefined;
    try driver.init();
    var pool: ImagePool = try .init(testing.allocator, &driver.device, null);

    var leased: [capacity]Leased = undefined;
    for (&leased) |*v| v.* = try pool.acquire(10, 10);
    fake.breakImage(0);
    leased[0].dmabuf.deinit();
    const other = try pool.acquire(10, 10);
    try testing.expect(other.image != leased[0].image);
    leased[0] = other;

    for (leased) |v| v.dmabuf.deinit();
    pool.deinit();
    try driver.deinit();
}

test "acquire cleans up after any failure" {
    var driver: fake.Driver = undefined;
    try driver.init();
    var pool: ImagePool = try .init(testing.allocator, &driver.device, null);

    // Fail at every object that an image needs.
    var n: usize = 0;
    const leased = while (true) : (n += 1) {
        fake.fail_after = n;
        break pool.acquire(10, 10) catch |err| {
            try testing.expectEqual(error.OutOfDeviceMemory, err);
            try testing.expectEqual(0, fake.liveObjects());
            try testing.expectEqual(0, pool.count());
            continue;
        };
    };
    try testing.expect(n >= 4);
    leased.dmabuf.deinit();
    fake.fail_after = null;

    // Fail to export the memory.
    driver.wrapper.dispatch.vkGetMemoryFdKHR = &fake.getMemoryFdUnknown;
    try testing.expectError(error.Unknown, pool.acquire(20, 20));
    try testing.expectEqual(0, fake.liveObjects());

    // Neither of the modifiers supports this.
    try testing.expectError(error.UnsupportedSize, pool.acquire(10, 1001));

    // The driver must not choose something that we didn't ask for.
    fake.image_modifier = 8;
    try testing.expectError(error.BadLayout, pool.acquire(20, 20));
    try testing.expectEqual(0, fake.liveObjects());

    pool.deinit();
    try driver.deinit();
}

test "running out of fds doesn't leak a lease or an fd" {
    var driver: fake.Driver = undefined;
    try driver.init();
    var pool: ImagePool = try .init(testing.allocator, &driver.device, null);

    const first = try pool.acquire(10, 10);
    first.dmabuf.deinit();

    // Leave room for one fd. The image has two planes.
    const limit = try posix.getrlimit(.NOFILE);
    const free: usize = @intCast(posix.system.dup(0));
    _ = posix.system.close(@intCast(free));
    try posix.setrlimit(.NOFILE, .{ .cur = free + 1, .max = limit.max });
    const result = pool.acquire(10, 10);
    try posix.setrlimit(.NOFILE, limit);
    try testing.expectError(error.FdLimitReached, result);

    const second = try pool.acquire(10, 10);
    try testing.expectEqual(first.image, second.image);
    second.dmabuf.deinit();
    pool.deinit();
    try driver.deinit();
}
