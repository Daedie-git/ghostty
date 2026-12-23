//! A DMABUF frame produced by exporting a GPU texture.
//! This may be used on apprts like GTK that require us to manually
//! export each frame and import them as textures in their UI scene graphs.
//!
//! Note that DMABUFs are independent of the graphics API used:
//! the OpenGL renderer allocates them with GBM, and Vulkan can
//! export them with a KHR external memory implementation. Therefore
//! this struct has to be placed parallel to the renderer
//! implementations.
pub const Dmabuf = @This();
pub const std = @import("std");

/// The maximum number of planes in a DMABUF that we support.
/// This matches the maximum found in apprts such as GTK.
pub const max_planes = 4;

/// Width of the texture in device pixels.
width: u32,

/// Height of the texture in device pixels.
height: u32,

/// DRM fourcc of the pixel format.
/// Ghostty renders RGBA/BGRA8 premultiplied.
fourcc: u32,

/// DRM modifier of the format.
modifier: u64,

/// Whether the data is premultiplied.
/// Ghostty's GL renderers output premultiplied alpha.
premultiplied: bool,

/// The DMABUF planes for a presented frame. The DMABUF owns the fds
/// and must either call `deinit` manually, or pass them to an apprt
/// that consumes them.
planes: Planes,

/// Tells the renderer that the frame isn't used anymore, if it needs to
/// know. A renderer that reuses its images must not draw to this one again
/// until then.
release: ?Release = null,

pub const Release = struct {
    context: *anyopaque,

    /// Called exactly once, by `deinit`, on whichever thread that is. The
    /// surface, its renderer and the render device may all be gone by then.
    func: *const fn (context: *anyopaque) void,
};

pub const Planes = struct {
    /// Number of planes. Valid planes are `planes[0..count]`.
    count: u8,

    /// File descriptor for each plane.
    fds: [max_planes]std.posix.fd_t = @splat(-1),

    /// Offset into the DMABUF where each plane starts, in bytes.
    offsets: [max_planes]c_int = @splat(0),

    /// Strides of each plane, in bytes.
    strides: [max_planes]c_int = @splat(0),

    /// Close all valid fds.
    pub fn deinit(self: Planes) void {
        for (self.fds[0..self.count]) |fd| {
            if (fd >= 0) _ = std.posix.system.close(fd);
        }
    }

    /// Validate the current planes. If any plane failed to export
    /// and has an invalid FD, we close all the known valid FDs
    /// and bail.
    pub fn validate(self: Planes) error{BadDmabuf}!void {
        var n_valid: usize = 0;
        while (n_valid < self.count) : (n_valid += 1) {
            if (self.fds[n_valid] < 0) {
                for (self.fds[0..n_valid]) |bad| _ = std.posix.system.close(bad);
                return error.BadDmabuf;
            }
        }
    }
};

pub fn deinit(self: Dmabuf) void {
    self.planes.deinit();
    if (self.release) |release| release.func(release.context);
}

test "deinit closes the planes before it calls release" {
    const testing = std.testing;
    const posix = std.posix;

    const State = struct {
        fd: posix.fd_t,
        calls: usize = 0,
        closed: bool = false,

        fn release(context: *anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(context));
            self.calls += 1;
            self.closed = posix.errno(
                posix.system.fcntl(self.fd, posix.F.GETFD),
            ) == .BADF;
        }
    };

    const fd = posix.system.dup(0);
    try testing.expect(fd >= 0);
    var state: State = .{ .fd = @intCast(fd) };

    var planes: Planes = .{ .count = 1 };
    planes.fds[0] = state.fd;
    const dmabuf: Dmabuf = .{
        .width = 1,
        .height = 1,
        .fourcc = 0,
        .modifier = 0,
        .premultiplied = true,
        .planes = planes,
        .release = .{ .context = &state, .func = &State.release },
    };
    dmabuf.deinit();

    try testing.expectEqual(1, state.calls);
    try testing.expect(state.closed);
}
