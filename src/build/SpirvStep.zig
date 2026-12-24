/// A zig build step that compiles a ".slang" file into a SPIR-V module
/// holding every entry point in the file.
const SpirvStep = @This();

const std = @import("std");
const RunStep = std.Build.Step.Run;
const LazyPath = std.Build.LazyPath;

pub const Options = struct {
    /// The name of the module to create.
    name: []const u8,

    /// The Slang source file.
    source: LazyPath,
};

output: LazyPath,

pub fn create(b: *std.Build, opts: Options) *SpirvStep {
    const self = b.allocator.create(SpirvStep) catch @panic("OOM");

    const run = RunStep.create(b, b.fmt("slangc {s}", .{opts.name}));
    if (b.findProgram(.{ .names = &.{"slangc"} })) |slangc| {
        run.addArg(slangc);
    } else {
        run.addArg("slangc");
        run.step.dependOn(&b.addFail(
            "slangc was not found in PATH. The Vulkan renderer needs the " ++
                "Slang compiler (https://shader-slang.org) at build time.",
        ).step);
    }
    run.addFileArg(opts.source);
    run.addArgs(&.{
        "-target",
        "spirv",

        // Keep the names of the entry points. By default Slang calls each
        // one "main".
        "-fvk-use-entrypoint-name",

        // Our matrices are column-major, as in GLSL and MSL. Slang's
        // default is configurable, so don't rely on it.
        "-matrix-layout-column-major",
        "-o",
    });
    const output = run.addOutputFileArg(b.fmt("{s}.spv", .{opts.name}));

    self.* = .{
        .output = output,
    };

    return self;
}
