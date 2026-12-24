//! Wrapper for handling render passes.
const Self = @This();

const global = @import("../../global.zig");
const Context = @import("Context.zig");
const Device = @import("Device.zig");
const Renderer = @import("../generic.zig").Renderer(Vulkan);
const RenderPass = @import("RenderPass.zig");
const Target = @import("Target.zig");
const Vulkan = @import("../Vulkan.zig");

/// Options for beginning a frame.
pub const Options = struct {
    ctx: *Context,
};

renderer: *Renderer,
recording: *Context.Recording,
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
    try target.setResolve(opts.ctx, renderer.needsAlphaResolve());
    const recording = try opts.ctx.begin(
        @intCast(target.width),
        @intCast(target.height),
    );
    recording.images_version = renderer.images_version;
    return .{
        .renderer = renderer,
        .target = target,
        .recording = recording,
    };
}

/// Add a render pass to this frame with the provided attachments.
/// Returns a RenderPass which allows render steps to be added.
pub inline fn renderPass(
    self: *const Self,
    attachments: []const RenderPass.Options.Attachment,
) RenderPass {
    return RenderPass.begin(.{
        .attachments = attachments,
        .recording = self.recording,
    });
}

/// Complete this frame and present the target.
///
/// If `sync` is true, this will block until the frame is presented.
pub fn complete(self: *const Self, sync: bool) void {
    if (self.target.resolve) |r| {
        RenderPass.resolve(self.recording, r.texture, r.pipeline);
    }
    const submitted = self.recording.submit(self.renderer, &completed);

    // The generic renderer holds its draw mutex here, so nothing else uses
    // the recording for another frame yet. If something is missing from the
    // frame then the next draw tries that again.
    if (!submitted or self.recording.incomplete) {
        self.renderer.setDrawFailed(true);
    }

    if (sync) self.recording.presented.waitUncancelable(global.io());
}

/// Called on the device's completion thread.
fn completed(submission: *Device.Submission, result: Device.Submission.Result) void {
    const recording: *Context.Recording = .fromSubmission(submission);
    const renderer: *Renderer = @ptrCast(@alignCast(recording.userdata));

    const frame = recording.finish(result);
    if (frame) |v|
        renderer.pushFrame(v, recording.images_version)
    else
        renderer.loseFrame(recording.images_version);
    const complete_frame = frame != null and !recording.incomplete;
    recording.presented.set(global.io());

    // This must be last. The renderer can start another frame with this
    // recording right away, or be destroyed.
    renderer.frameCompleted(if (complete_frame) .healthy else .unhealthy);
}
