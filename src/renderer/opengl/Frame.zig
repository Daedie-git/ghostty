//! Wrapper for handling render passes.
const Self = @This();

const std = @import("std");
const Allocator = std.mem.Allocator;
const gl = @import("opengl");

const global = @import("../../global.zig");
const Renderer = @import("../generic.zig").Renderer(OpenGL);
const OpenGL = @import("../OpenGL.zig");
const Target = @import("Target.zig");
const RenderPass = @import("RenderPass.zig");

const log = std.log.scoped(.opengl);

/// Options for beginning a frame.
pub const Options = struct {};

renderer: *Renderer,
target: *Target,

/// Begin encoding a frame.
pub fn begin(
    opts: Options,
    /// Once the frame has been completed, the `frameCompleted` method
    /// on the renderer is called with the health status of the frame.
    renderer: *Renderer,
    /// The target is presented via the provided renderer's API when completed.
    target: *Target,
) !Self {
    _ = opts;

    return .{
        .renderer = renderer,
        .target = target,
    };
}

/// Add a render pass to this frame with the provided attachments.
/// Returns a RenderPass which allows render steps to be added.
pub inline fn renderPass(
    self: *const Self,
    attachments: []const RenderPass.Options.Attachment,
) RenderPass {
    _ = self;
    return RenderPass.begin(.{ .attachments = attachments });
}

/// Complete this frame and present the target.
///
/// If `sync` is true, this will block until the frame is presented.
///
/// NOTE: For OpenGL, `sync` is ignored and we never block, instead
/// pushing the newly presented and exported frame to the frame queue.
pub fn complete(self: *const Self, sync: bool) void {
    _ = sync;

    // A draw error prevents presentation, but presentation itself can fail too.
    const presented_frame: ?OpenGL.ExportedFrame = if (gl.errors.getError()) frame: {
        const presentation_health = self.renderer.presentationHealth();
        const frame = self.renderer.api.present(
            self.target.*,
            presentation_health,
            if (self.renderer.needsAlphaResolve()) &self.renderer.shaders else null,
        ) catch |err| {
            log.warn("failed to present render target: err={}", .{err});
            break :frame null;
        };

        // If we were allowed to export a DMABUF but got CPU memory back,
        // the export failed. That's usually permanent (e.g. a driver
        // without DMABUF export, like Mesa under WSL), so stop trying and
        // use CPU presentation from now on instead of failing every frame.
        if (presentation_health == .healthy and frame == .memory) {
            self.renderer.setPresentationHealth(.unhealthy);
        }

        break :frame frame;
    } else |_| null;

    // Sync after frame draw AND frame present GL calls.
    gl.finish();

    if (presented_frame) |frame| {
        self.renderer.pushFrame(frame, 0);
    } else {
        // Don't skip the next requested draw even if the terminal is unchanged.
        self.renderer.setDrawFailed(true);
    }
    self.renderer.frameCompleted(if (presented_frame != null) .healthy else .unhealthy);
}
