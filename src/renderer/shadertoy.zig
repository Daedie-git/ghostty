const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const ArenaAllocator = std.heap.ArenaAllocator;
const glslang = @import("glslang");
const spvcross = @import("spirv_cross");
const configpkg = @import("../config.zig");
const compat_file = @import("../lib/compat/file.zig");
const global = @import("../global.zig");

const log = std.log.scoped(.shadertoy);

/// The uniform struct used for shadertoy shaders.
pub const Uniforms = extern struct {
    resolution: [3]f32 align(16),
    time: f32 align(4),
    time_delta: f32 align(4),
    frame_rate: f32 align(4),
    frame: i32 align(4),
    channel_time: [4][4]f32 align(16),
    channel_resolution: [4][4]f32 align(16),
    mouse: [4]f32 align(16),
    date: [4]f32 align(16),
    sample_rate: f32 align(4),
    current_cursor: [4]f32 align(16),
    previous_cursor: [4]f32 align(16),
    current_cursor_color: [4]f32 align(16),
    previous_cursor_color: [4]f32 align(16),
    current_cursor_style: i32 align(4),
    previous_cursor_style: i32 align(4),
    cursor_visible: i32 align(4),
    cursor_change_time: f32 align(4),
    time_focus: f32 align(4),
    focus: i32 align(4),
    palette: [256][4]f32 align(16),
    background_color: [4]f32 align(16),
    foreground_color: [4]f32 align(16),
    cursor_color: [4]f32 align(16),
    cursor_text: [4]f32 align(16),
    selection_foreground_color: [4]f32 align(16),
    selection_background_color: [4]f32 align(16),
};

/// The target to load shaders for.
pub const Target = enum {
    glsl,
    msl,
    spirv,

    /// The type of a shader loaded for this target.
    pub fn Shader(comptime self: Target) type {
        return switch (self) {
            // Source code
            .glsl, .msl => [:0]const u8,
            // A module, which is a stream of 32-bit words
            .spirv => []const u32,
        };
    }
};

/// Load a set of shaders from files and convert them to the target
/// format. The shader order is preserved.
pub fn loadFromFiles(
    alloc_gpa: Allocator,
    paths: configpkg.RepeatablePath,
    comptime target: Target,
) ![]const target.Shader() {
    var list: std.ArrayList(target.Shader()) = .empty;
    defer list.deinit(alloc_gpa);
    errdefer for (list.items) |shader| alloc_gpa.free(shader);

    for (paths.value.items) |item| {
        const path, const optional = switch (item) {
            .optional => |path| .{ path, true },
            .required => |path| .{ path, false },
        };

        const shader = loadFromFile(alloc_gpa, path, target) catch |err| {
            if (err == error.FileNotFound and optional) {
                continue;
            }

            return err;
        };
        log.info("loaded custom shader path={s}", .{path});
        try list.append(alloc_gpa, shader);
    }

    return try list.toOwnedSlice(alloc_gpa);
}

/// Load a single shader from a file and convert it to the target language
/// ready to be used with renderers.
pub fn loadFromFile(
    alloc_gpa: Allocator,
    path: []const u8,
    comptime target: Target,
) !target.Shader() {
    var arena = ArenaAllocator.init(alloc_gpa);
    defer arena.deinit();
    const alloc = arena.allocator();

    // Read it all into memory -- we don't expect shaders to be large.
    const src = src: {
        // Load the shader file
        const cwd = std.Io.Dir.cwd();
        const file = try cwd.openFile(global.io(), path, .{});
        defer file.close(global.io());
        break :src try compat_file.readToEndAlloc(
            file,
            alloc,
            4 * 1024 * 1024, // 4MB
        );
    };

    // Convert to full GLSL
    const glsl: [:0]const u8 = glsl: {
        var stream: std.Io.Writer.Allocating = .init(alloc);
        try glslFromShader(&stream.writer, src);
        try stream.writer.writeByte(0);
        break :glsl stream.written()[0 .. stream.written().len - 1 :0];
    };

    // Convert to SPIR-V
    const spirv: []align(@alignOf(u32)) const u8 = spirv: {
        var stream: std.Io.Writer.Allocating = .init(alloc);
        var errlog: SpirvLog = .{ .alloc = alloc };
        defer errlog.deinit();
        spirvFromGlsl(&stream.writer, &errlog, glsl) catch |err| {
            if (errlog.info.len > 0 or errlog.debug.len > 0) {
                log.warn("spirv error path={s} info={s} debug={s}", .{
                    path,
                    errlog.info,
                    errlog.debug,
                });
            }

            return err;
        };

        // SpirV pointer must be aligned to 4 bytes since we expect
        // a slice of words.
        var list: std.array_list.Aligned(u8, .of(u32)) = .empty;
        try list.appendSlice(alloc, stream.written());
        break :spirv list.items;
    };

    // Convert to the target
    return switch (target) {
        // Important: using the alloc_gpa here on purpose because this
        // is the final result that will be returned to the caller.
        .glsl => try glslFromSpv(alloc_gpa, spirv),
        .msl => try mslFromSpv(alloc_gpa, spirv),
        .spirv => blk: {
            const words: []const u32 = @ptrCast(spirv);
            try checkVulkanShader(path, words);
            break :blk try alloc_gpa.dupe(u32, words);
        },
    };
}

/// Vulkan requires us to check compatibility *before* creating a shader
/// module. The driver need not return an error for an unsupported shader.
/// This is glslang's own output, not arbitrary SPIR-V, so we can trust the
/// instruction lengths and the declarations in shadertoy_prefix.glsl.
fn checkVulkanShader(path: []const u8, words: []const u32) !void {
    const c = spvcross.c;
    // glslang emits the prefix declarations even when unused. They already
    // occupy both bindings (iChannel0 and Globals) and output location 0.
    var bindings = [_]bool{ false, false };
    var output = false;
    var rest = words[5..]; // Skip the SPIR-V header.
    while (rest.len > 0) {
        const len = rest[0] >> 16;
        const operands = rest[1..len];
        defer rest = rest[len..];
        switch (rest[0] & 0xffff) {
            c.SpvOpCapability => switch (operands[0]) {
                // No optional device features are enabled for custom shaders.
                c.SpvCapabilityMatrix,
                c.SpvCapabilityShader,
                c.SpvCapabilityImageQuery,
                c.SpvCapabilityDerivativeControl,
                => {},
                else => |capability| {
                    const name = switch (capability) {
                        c.SpvCapabilityFloat64 => "Float64",
                        c.SpvCapabilitySampleRateShading => "SampleRateShading",
                        else => "unsupported",
                    };
                    log.warn("custom shader path={s} requires SPIR-V capability {s} ({d})", .{
                        path, name, capability,
                    });
                    return error.UnsupportedShaderCapability;
                },
            },
            c.SpvOpDecorate => switch (operands[1]) {
                c.SpvDecorationDescriptorSet => if (operands[2] != 0) {
                    log.warn("custom shader path={s} requires descriptor set {d}", .{ path, operands[2] });
                    return error.UnsupportedShaderResource;
                },
                c.SpvDecorationBinding => {
                    const binding = operands[2];
                    if (binding >= bindings.len or bindings[binding]) {
                        log.warn("custom shader path={s} requires another resource at binding {d}", .{
                            path, binding,
                        });
                        return error.UnsupportedShaderResource;
                    }
                    bindings[binding] = true;
                },
                c.SpvDecorationLocation => {
                    if (operands[2] != 0 or output) {
                        log.warn("custom shader path={s} requires extra stage I/O at location {d}", .{
                            path, operands[2],
                        });
                        return error.UnsupportedShaderResource;
                    }
                    output = true;
                },
                else => {},
            },
            c.SpvOpMemberDecorate => if (operands[2] == c.SpvDecorationLocation) {
                log.warn("custom shader path={s} requires block member at location {d}", .{ path, operands[3] });
                return error.UnsupportedShaderResource;
            },
            c.SpvOpVariable => if (operands[2] == c.SpvStorageClassPushConstant) {
                log.warn("custom shader path={s} requires push constants", .{path});
                return error.UnsupportedShaderResource;
            },
            else => {},
        }
    }
}

/// Convert a ShaderToy shader into valid GLSL.
///
/// ShaderToy shaders aren't full shaders, they're just implementing a
/// mainImage function and don't define any of the uniforms. This function
/// will convert the ShaderToy shader into a valid GLSL shader that can be
/// compiled and linked.
pub fn glslFromShader(writer: *std.Io.Writer, src: []const u8) !void {
    const prefix = @embedFile("shaders/shadertoy_prefix.glsl");
    try writer.writeAll(prefix);
    try writer.writeAll("\n\n");
    try writer.writeAll(src);
}

/// Convert a GLSL shader into SPIR-V assembly.
pub fn spirvFromGlsl(
    writer: *std.Io.Writer,
    errlog: ?*SpirvLog,
    src: [:0]const u8,
) !void {
    // So we can run unit tests without fear.
    if (builtin.is_test) try glslang.testing.ensureInit();

    const c = glslang.c;
    const input: c.glslang_input_t = .{
        .language = c.GLSLANG_SOURCE_GLSL,
        .stage = c.GLSLANG_STAGE_FRAGMENT,
        .client = c.GLSLANG_CLIENT_VULKAN,
        .client_version = c.GLSLANG_TARGET_VULKAN_1_2,
        .target_language = c.GLSLANG_TARGET_SPV,
        .target_language_version = c.GLSLANG_TARGET_SPV_1_5,
        .code = src.ptr,
        .default_version = 100,
        .default_profile = c.GLSLANG_NO_PROFILE,
        .force_default_version_and_profile = 0,
        .forward_compatible = 0,
        .messages = c.GLSLANG_MSG_DEFAULT_BIT,
        .resource = c.glslang_default_resource(),
    };

    const shader = try glslang.Shader.create(&input);
    defer shader.delete();

    shader.preprocess(&input) catch |err| {
        if (errlog) |ptr| ptr.fromShader(shader) catch {};
        return err;
    };
    shader.parse(&input) catch |err| {
        if (errlog) |ptr| ptr.fromShader(shader) catch {};
        return err;
    };

    const program = try glslang.Program.create();
    defer program.delete();
    program.addShader(shader);
    program.link(
        c.GLSLANG_MSG_SPV_RULES_BIT |
            c.GLSLANG_MSG_VULKAN_RULES_BIT,
    ) catch |err| {
        if (errlog) |ptr| ptr.fromProgram(program) catch {};
        return err;
    };
    program.spirvGenerate(c.GLSLANG_STAGE_FRAGMENT);
    const size = program.spirvGetSize();
    const ptr = try program.spirvGetPtr();
    const ptr_u8: [*]u8 = @ptrCast(ptr);
    const slice_u8: []u8 = ptr_u8[0 .. size * 4];
    try writer.writeAll(slice_u8);
}

/// Retrieve errors from spirv compilation.
pub const SpirvLog = struct {
    alloc: Allocator,
    info: [:0]const u8 = "",
    debug: [:0]const u8 = "",

    pub fn deinit(self: *const SpirvLog) void {
        if (self.info.len > 0) self.alloc.free(self.info);
        if (self.debug.len > 0) self.alloc.free(self.debug);
    }

    fn fromShader(self: *SpirvLog, shader: *glslang.Shader) !void {
        const info = try shader.getInfoLog();
        const debug = try shader.getDebugInfoLog();
        self.info = "";
        self.debug = "";
        if (info.len > 0) self.info = try self.alloc.dupeSentinel(u8, info, 0);
        if (debug.len > 0) self.debug = try self.alloc.dupeSentinel(u8, debug, 0);
    }

    fn fromProgram(self: *SpirvLog, program: *glslang.Program) !void {
        const info = try program.getInfoLog();
        const debug = try program.getDebugInfoLog();
        self.info = "";
        self.debug = "";
        if (info.len > 0) self.info = try self.alloc.dupeSentinel(u8, info, 0);
        if (debug.len > 0) self.debug = try self.alloc.dupeSentinel(u8, debug, 0);
    }
};

/// Convert SPIR-V binary to MSL.
pub fn mslFromSpv(alloc: Allocator, spv: []const u8) ![:0]const u8 {
    const c = spvcross.c;
    return try spvCross(alloc, spvcross.c.SPVC_BACKEND_MSL, spv, (struct {
        fn setOptions(options: c.spvc_compiler_options) error{SpvcFailed}!void {
            // We enable decoration binding, because we need this
            // to properly locate the uniform block to index 1.
            if (c.spvc_compiler_options_set_bool(
                options,
                c.SPVC_COMPILER_OPTION_MSL_ENABLE_DECORATION_BINDING,
                c.SPVC_TRUE,
            ) != c.SPVC_SUCCESS) {
                return error.SpvcFailed;
            }
        }
    }).setOptions);
}

/// Convert SPIR-V binary to GLSL.
pub fn glslFromSpv(alloc: Allocator, spv: []const u8) ![:0]const u8 {
    const GLSL_VERSION = 430;

    const c = spvcross.c;
    return try spvCross(alloc, c.SPVC_BACKEND_GLSL, spv, (struct {
        fn setOptions(options: c.spvc_compiler_options) error{SpvcFailed}!void {
            if (c.spvc_compiler_options_set_uint(
                options,
                c.SPVC_COMPILER_OPTION_GLSL_VERSION,
                GLSL_VERSION,
            ) != c.SPVC_SUCCESS) {
                return error.SpvcFailed;
            }
        }
    }).setOptions);
}

fn spvCross(
    alloc: Allocator,
    backend: spvcross.c.spvc_backend,
    spv: []const u8,
    comptime optionsFn_: ?*const fn (c: spvcross.c.spvc_compiler_options) error{SpvcFailed}!void,
) ![:0]const u8 {
    // Spir-V is always a multiple of 4 because it is written as a series of words
    if (@mod(spv.len, 4) != 0) return error.SpirvInvalid;

    // Compiler context
    const c = spvcross.c;
    var ctx: c.spvc_context = undefined;
    if (c.spvc_context_create(&ctx) != c.SPVC_SUCCESS) return error.SpvcFailed;
    defer c.spvc_context_destroy(ctx);

    // It would be better to get this out into an output parameter to
    // show users but for now we can just log it.
    c.spvc_context_set_error_callback(ctx, @ptrCast(&(struct {
        fn callback(_: ?*anyopaque, msg_ptr: [*c]const u8) callconv(.c) void {
            const msg = std.mem.sliceTo(msg_ptr, 0);
            std.log.warn("spirv-cross error message={s}", .{msg});
        }
    }).callback), null);

    // Parse the Spir-V binary to an IR
    var ir: c.spvc_parsed_ir = undefined;
    if (c.spvc_context_parse_spirv(
        ctx,
        @ptrCast(@alignCast(spv.ptr)),
        spv.len / 4,
        &ir,
    ) != c.SPVC_SUCCESS) {
        return error.SpvcFailed;
    }

    // Build our compiler to GLSL
    var compiler: c.spvc_compiler = undefined;
    if (c.spvc_context_create_compiler(
        ctx,
        backend,
        ir,
        c.SPVC_CAPTURE_MODE_TAKE_OWNERSHIP,
        &compiler,
    ) != c.SPVC_SUCCESS) {
        return error.SpvcFailed;
    }

    // Setup our options if we have any
    if (optionsFn_) |optionsFn| {
        var options: c.spvc_compiler_options = undefined;
        if (c.spvc_compiler_create_compiler_options(compiler, &options) != c.SPVC_SUCCESS) {
            return error.SpvcFailed;
        }

        try optionsFn(options);

        if (c.spvc_compiler_install_compiler_options(compiler, options) != c.SPVC_SUCCESS) {
            return error.SpvcFailed;
        }
    }

    // Compile the resulting string. This string pointer is owned by the
    // context so we don't need to free it.
    var result: [*:0]const u8 = undefined;
    if (c.spvc_compiler_compile(compiler, @ptrCast(&result)) != c.SPVC_SUCCESS) {
        return error.SpvcFailed;
    }

    return try alloc.dupeSentinel(u8, std.mem.sliceTo(result, 0), 0);
}

/// Convert ShaderToy shader to null-terminated glsl for testing.
fn testGlslZ(alloc: Allocator, src: []const u8) ![:0]const u8 {
    var buf: std.Io.Writer.Allocating = .init(alloc);
    defer buf.deinit();
    try glslFromShader(&buf.writer, src);
    return try buf.toOwnedSliceSentinel(0);
}

test "custom shader selection uniform layout matches compiled GLSL" {
    const testing = std.testing;
    const c = spvcross.c;
    const src = try testGlslZ(testing.allocator,
        \\void mainImage(out vec4 color, in vec2 pixel) {
        \\    color = vec4(iSelectionForegroundColor + iSelectionBackgroundColor, 1.0);
        \\}
    );
    defer testing.allocator.free(src);

    var buf: [4096 * 4]u8 align(4) = undefined;
    var writer: std.Io.Writer = .fixed(&buf);
    try spirvFromGlsl(&writer, null, src);

    var ctx: c.spvc_context = undefined;
    try testing.expectEqual(c.SPVC_SUCCESS, c.spvc_context_create(&ctx));
    defer c.spvc_context_destroy(ctx);
    var ir: c.spvc_parsed_ir = undefined;
    try testing.expectEqual(c.SPVC_SUCCESS, c.spvc_context_parse_spirv(
        ctx,
        @ptrCast(&buf),
        writer.buffered().len / 4,
        &ir,
    ));
    var compiler: c.spvc_compiler = undefined;
    try testing.expectEqual(c.SPVC_SUCCESS, c.spvc_context_create_compiler(
        ctx,
        c.SPVC_BACKEND_NONE,
        ir,
        c.SPVC_CAPTURE_MODE_TAKE_OWNERSHIP,
        &compiler,
    ));
    var resources: c.spvc_resources = undefined;
    try testing.expectEqual(c.SPVC_SUCCESS, c.spvc_compiler_create_shader_resources(compiler, &resources));
    var blocks: [*c]const c.spvc_reflected_resource = undefined;
    var count: usize = 0;
    try testing.expectEqual(c.SPVC_SUCCESS, c.spvc_resources_get_resource_list_for_type(
        resources,
        c.SPVC_RESOURCE_TYPE_UNIFORM_BUFFER,
        &blocks,
        &count,
    ));
    try testing.expectEqual(@as(usize, 1), count);
    const id = blocks[0].base_type_id;
    const typ = c.spvc_compiler_get_type_handle(compiler, id);

    inline for (.{
        .{ "selection_foreground_color", "iSelectionForegroundColor" },
        .{ "selection_background_color", "iSelectionBackgroundColor" },
    }) |field| {
        var found = false;
        for (0..c.spvc_type_get_num_member_types(typ)) |i| {
            const index: c_uint = @intCast(i);
            const name = std.mem.span(c.spvc_compiler_get_member_name(compiler, id, index));
            if (!std.mem.eql(u8, field[1], name)) continue;
            var offset: c_uint = 0;
            try testing.expectEqual(c.SPVC_SUCCESS, c.spvc_compiler_type_struct_member_offset(compiler, typ, index, &offset));
            try testing.expectEqual(@offsetOf(Uniforms, field[0]), offset);
            found = true;
            break;
        }
        try testing.expect(found);
    }
}

test "spirv" {
    const testing = std.testing;
    const alloc = testing.allocator;

    const src = try testGlslZ(alloc, test_crt);
    defer alloc.free(src);

    var buf: [4096 * 4]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buf);
    try spirvFromGlsl(&writer, null, src);
}

test "spirv invalid" {
    const testing = std.testing;
    const alloc = testing.allocator;

    const src = try testGlslZ(alloc, test_invalid);
    defer alloc.free(src);

    var buf: [4096 * 4]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buf);

    var errlog: SpirvLog = .{ .alloc = alloc };
    defer errlog.deinit();
    try testing.expectError(error.GlslangFailed, spirvFromGlsl(&writer, &errlog, src));
    try testing.expect(errlog.info.len > 0);
}

test "shadertoy to msl" {
    const testing = std.testing;
    const alloc = testing.allocator;

    const src = try testGlslZ(alloc, test_crt);
    defer alloc.free(src);

    var buf: std.Io.Writer.Allocating = .init(alloc);
    defer buf.deinit();
    try spirvFromGlsl(&buf.writer, null, src);

    // TODO: Replace this with an aligned version of Writer.Allocating
    var spvlist: std.array_list.Aligned(u8, .of(u32)) = .empty;
    defer spvlist.deinit(alloc);
    try spvlist.appendSlice(alloc, buf.written());

    const msl = try mslFromSpv(alloc, spvlist.items);
    defer alloc.free(msl);
}

test "shadertoy to glsl" {
    const testing = std.testing;
    const alloc = testing.allocator;

    const src = try testGlslZ(alloc, test_crt);
    defer alloc.free(src);

    var buf: std.Io.Writer.Allocating = .init(alloc);
    defer buf.deinit();
    try spirvFromGlsl(&buf.writer, null, src);

    // TODO: Replace this with an aligned version of Writer.Allocating
    var spvlist: std.array_list.Aligned(u8, .of(u32)) = .empty;
    defer spvlist.deinit(alloc);
    try spvlist.appendSlice(alloc, buf.written());

    const glsl = try glslFromSpv(alloc, spvlist.items);
    defer alloc.free(glsl);

    // log.warn("glsl={s}", .{glsl});
}

test "Vulkan accepts only supported Shadertoy capabilities and resources" {
    const testing = std.testing;
    const alloc = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "shader.glsl", .data = "" });
    const file = try tmp.dir.realPathFileAlloc(testing.io, "shader.glsl", alloc);
    defer alloc.free(file);

    for ([_][]const u8{
        test_crt,
        test_focus,
        "void mainImage(out vec4 c, in vec2 p) { c = vec4(0.5); }",
        "#extension GL_ARB_derivative_control : require\n" ++
            "void mainImage(out vec4 c, in vec2 p) { c = vec4(textureSize(iChannel0, 0), dFdxFine(p.x), 1); }",
    }) |source| {
        try tmp.dir.writeFile(testing.io, .{ .sub_path = "shader.glsl", .data = source });
        alloc.free(try loadFromFile(alloc, file, .spirv));
    }

    for ([_][]const u8{
        "void mainImage(out vec4 c, in vec2 p) { c = vec4(double(p.x) * 2.0lf); }",
        "void mainImage(out vec4 c, in vec2 p) { c = vec4(gl_SampleID); }",
    }) |source| {
        try tmp.dir.writeFile(testing.io, .{ .sub_path = "shader.glsl", .data = source });
        try testing.expectError(error.UnsupportedShaderCapability, loadFromFile(alloc, file, .spirv));
    }

    const main = "\nvoid mainImage(out vec4 c, in vec2 p) { c = vec4(1); }";
    for ([_][]const u8{
        "layout(binding=5) uniform sampler2D s;" ++ main,
        "layout(set=1, binding=0) uniform sampler2D s;" ++ main,
        "layout(binding=0) uniform samplerCube s;" ++ main,
        "layout(binding=1) uniform Extra { float value; };" ++ main,
        "layout(push_constant) uniform Extra { float value; };" ++ main,
        "layout(location=0) in vec2 uv;" ++ main,
        "#extension GL_ARB_enhanced_layouts : require\n" ++
            "in Extra { layout(location=0) vec2 uv; };" ++ main,
    }) |source| {
        try tmp.dir.writeFile(testing.io, .{ .sub_path = "shader.glsl", .data = source });
        try testing.expectError(error.UnsupportedShaderResource, loadFromFile(alloc, file, .spirv));
    }
}

test "load shadertoy for each target" {
    const testing = std.testing;
    const alloc = testing.allocator;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "crt.glsl", .data = test_crt });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "invalid.glsl", .data = test_invalid });
    const crt = try tmp.dir.realPathFileAlloc(testing.io, "crt.glsl", alloc);
    defer alloc.free(crt);
    const invalid = try tmp.dir.realPathFileAlloc(testing.io, "invalid.glsl", alloc);
    defer alloc.free(invalid);

    inline for (comptime std.enums.values(Target)) |target| {
        const shader = try loadFromFile(alloc, crt, target);
        defer alloc.free(shader);
        switch (target) {
            .glsl => try testing.expect(std.mem.startsWith(u8, shader, "#version 430")),
            .msl => try testing.expect(std.mem.indexOf(u8, shader, "main0") != null),
            .spirv => try testing.expectEqual(spvcross.c.SpvMagicNumber, shader[0]),
        }

        try testing.expectError(
            error.GlslangFailed,
            loadFromFile(alloc, invalid, target),
        );
    }
}

const test_crt = @embedFile("shaders/test_shadertoy_crt.glsl");
const test_invalid = @embedFile("shaders/test_shadertoy_invalid.glsl");
const test_focus = @embedFile("shaders/test_shadertoy_focus.glsl");
