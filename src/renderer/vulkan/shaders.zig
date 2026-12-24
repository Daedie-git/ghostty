const std = @import("std");
const Allocator = std.mem.Allocator;
const vk = @import("vulkan");
const math = @import("../../math.zig");
const Context = @import("Context.zig");
const Device = @import("Device.zig");
const Pipeline = @import("Pipeline.zig");

const log = std.log.scoped(.vulkan);

/// The built-in shaders: a single SPIR-V module, compiled from
/// `../shaders/shaders.slang` at build time, with every entry point.
///
/// SPIR-V is a stream of 32-bit words, so Vulkan requires this alignment.
pub const module align(@alignOf(u32)) = @embedFile("ghostty_spirv").*;

/// The descriptor bindings of the built-in shaders, all in set 0. Slang
/// assigns them in the order the resources are declared in the source.
///
/// Custom shaders use the first two for the screen texture and their
/// uniforms (see `../shaders/shadertoy_prefix.glsl`).
pub const Binding = enum(u32) {
    image_texture = 0,
    uniforms = 1,
    bg_cells = 2,
    atlas_grayscale = 3,
    atlas_color = 4,

    pub fn descriptorType(self: Binding) vk.DescriptorType {
        return switch (self) {
            .uniforms => .uniform_buffer,
            .bg_cells => .storage_buffer,
            .image_texture,
            .atlas_grayscale,
            .atlas_color,
            => .combined_image_sampler,
        };
    }
};

const pipeline_descs: []const struct { [:0]const u8, PipelineDescription } = &.{
    .{ "bg_color", .{
        .vertex_fn = "full_screen_vertex",
        .fragment_fn = "bg_color_fragment",
        .blending_enabled = false,
    } },
    .{ "cell_bg", .{
        .vertex_fn = "full_screen_vertex",
        .fragment_fn = "cell_bg_fragment",
    } },
    .{ "cell_text", .{
        .vertex_attributes = CellText,
        .vertex_fn = "cell_text_vertex",
        .fragment_fn = "cell_text_fragment",
        .textures = &.{ .atlas_grayscale, .atlas_color },
    } },
    .{ "image", .{
        .vertex_attributes = Image,
        .vertex_fn = "image_vertex",
        .fragment_fn = "image_fragment",
        .textures = &.{.image_texture},
    } },
    .{ "bg_image", .{
        .vertex_attributes = BgImage,
        .vertex_fn = "bg_image_vertex",
        .fragment_fn = "bg_image_fragment",
        .textures = &.{.image_texture},
    } },
};

/// All the comptime-known info about a pipeline, so that
/// we can define them ahead-of-time in an ergonomic way.
const PipelineDescription = struct {
    vertex_attributes: ?type = null,
    vertex_fn: [:0]const u8,
    fragment_fn: [:0]const u8,
    textures: []const Binding = &.{},
    blending_enabled: bool = true,
};

/// The built-in pipelines for one target format. We create a type for this
/// based on our desc array.
pub const PipelineCollection = t: {
    var names: [pipeline_descs.len][]const u8 = undefined;
    var types: [pipeline_descs.len]type = @splat(Pipeline);
    var attrs: [pipeline_descs.len]std.lang.Type.Struct.FieldAttributes = @splat(.{
        .@"align" = @alignOf(Pipeline),
    });

    for (pipeline_descs, &names) |pipeline, *name| {
        name.* = pipeline[0];
    }
    break :t @Struct(.auto, null, &names, &types, &attrs);
};

fn builtinModule(vkd: vk.DeviceProxy) !vk.ShaderModule {
    return vkd.createShaderModule(&.{
        .code_size = module.len,
        .p_code = @ptrCast(&module),
    }, null);
}

pub fn initPipelines(device: *const Device, format: vk.Format) !PipelineCollection {
    const vkd = device.vkd;
    const shader_module = try builtinModule(vkd);
    defer vkd.destroyShaderModule(shader_module, null);

    var result: PipelineCollection = undefined;
    var initialized: usize = 0;
    errdefer inline for (pipeline_descs, 0..) |pipeline, i| {
        if (i < initialized) @field(result, pipeline[0]).deinit(vkd);
    };

    inline for (pipeline_descs) |pipeline| {
        const name, const desc = pipeline;
        @field(result, name) = try .init(desc.vertex_attributes, .{
            .vkd = vkd,
            .layout = device.pipeline_layout,
            .vertex_module = shader_module,
            .fragment_module = shader_module,
            .vertex_fn = desc.vertex_fn,
            .fragment_fn = desc.fragment_fn,
            .format = format,
            .textures = desc.textures,
            .blending_enabled = desc.blending_enabled,
        });
        initialized += 1;
    }

    return result;
}

pub fn deinitPipelines(device: *const Device, pipelines: *const PipelineCollection) void {
    inline for (pipeline_descs) |pipeline| {
        @field(pipelines, pipeline[0]).deinit(device.vkd);
    }
}

/// This contains the state for the shaders used by the Vulkan renderer.
pub const Shaders = struct {
    /// Collection of available render pipelines. The device owns these and
    /// shares them between all surfaces.
    pipelines: PipelineCollection,

    ctx: *Context,

    /// Postprocess pipelines owned by this surface, in configuration order.
    post_pipelines: []const Pipeline = &.{},

    /// Set to true when deinited.
    defunct: bool = false,

    pub const uninit: Shaders = .{
        .pipelines = undefined,
        .ctx = undefined,
        .defunct = true,
    };

    pub fn init(
        alloc: Allocator,
        ctx: *Context,
        format: vk.Format,
        post_shaders: []const []const u32,
    ) !Shaders {
        return .{
            .pipelines = try ctx.device.builtinPipelines(format),
            .ctx = ctx,
            .post_pipelines = initPostPipelines(alloc, ctx, format, post_shaders) catch |err| failed: {
                // Keep drawing the terminal, without any part of the chain.
                log.warn("disabling custom shaders: failed to create postprocess pipelines err={}", .{err});
                break :failed &.{};
            },
        };
    }

    pub fn deinit(self: *Shaders, alloc: Allocator) void {
        if (self.defunct) return;
        self.defunct = true;

        for (self.post_pipelines) |pipeline| self.ctx.retire(.{ .pipeline = pipeline.pipeline });
        alloc.free(self.post_pipelines);
    }
};

fn initPostPipelines(
    alloc: Allocator,
    ctx: *Context,
    format: vk.Format,
    post_shaders: []const []const u32,
) ![]const Pipeline {
    if (post_shaders.len == 0) return &.{};

    const vkd = ctx.device.vkd;
    const vertex = try builtinModule(vkd);
    defer vkd.destroyShaderModule(vertex, null);

    const pipelines = try alloc.alloc(Pipeline, post_shaders.len);
    errdefer alloc.free(pipelines);
    var initialized: usize = 0;
    errdefer for (pipelines[0..initialized]) |pipeline| {
        pipeline.deinit(vkd);
        ctx.removeResource();
    };

    for (post_shaders, pipelines) |code, *pipeline| {
        const fragment = try vkd.createShaderModule(&.{
            .code_size = std.mem.sliceAsBytes(code).len,
            .p_code = code.ptr,
        }, null);
        defer vkd.destroyShaderModule(fragment, null);

        try ctx.addResource();
        errdefer ctx.removeResource();
        pipeline.* = try .init(null, .{
            .vkd = vkd,
            .layout = ctx.device.pipeline_layout,
            .vertex_module = vertex,
            .vertex_fn = "full_screen_vertex",
            .fragment_module = fragment,
            .fragment_fn = "main",
            .format = format,
            .textures = &.{.image_texture},
            .blending_enabled = false,
        });
        initialized += 1;
    }
    return pipelines;
}

/// The uniforms that are passed to our shaders.
pub const Uniforms = extern struct {
    /// The projection matrix for turning world coordinates to normalized.
    /// This is calculated based on the size of the screen.
    projection_matrix: [4][4]f32 align(16),

    /// Size of the screen (render target) in pixels.
    screen_size: [2]f32 align(8),

    /// Size of a single cell in pixels, unscaled.
    cell_size: [2]f32 align(8),

    /// Size of the grid in columns and rows.
    grid_size: [2]u16 align(4),

    /// The padding around the terminal grid in pixels. In order:
    /// top, right, bottom, left.
    grid_padding: [4]f32 align(16),

    /// Bit mask defining which directions to
    /// extend cell colors in to the padding.
    /// Order, LSB first: left, right, up, down
    padding_extend: PaddingExtend align(4),

    /// The minimum contrast ratio for text. The contrast ratio is calculated
    /// according to the WCAG 2.0 spec.
    min_contrast: f32 align(4),

    /// The cursor position and color.
    cursor_pos: [2]u16 align(4),
    cursor_color: [4]u8 align(4),

    /// The background color for the whole surface.
    bg_color: [4]u8 align(4),

    /// Various booleans, in a packed struct for space efficiency.
    bools: Bools align(4),

    const Bools = packed struct(u32) {
        /// Whether the cursor is 2 cells wide.
        cursor_wide: bool,

        /// Indicates that colors provided to the shader are already in
        /// the P3 color space, so they don't need to be converted from
        /// sRGB.
        use_display_p3: bool,

        /// Indicates that the color attachments for the shaders have
        /// an `*_srgb` pixel format, which means the shaders need to
        /// output linear RGB colors rather than gamma encoded colors,
        /// since blending will be performed in linear space and then
        /// the GPU will re-encode the colors for storage.
        use_linear_blending: bool,

        /// Enables a weight correction step that makes text rendered
        /// with linear alpha blending have a similar apparent weight
        /// (thickness) to gamma-incorrect blending.
        use_linear_correction: bool = false,

        _padding: u28 = 0,
    };

    const PaddingExtend = packed struct(u32) {
        left: bool = false,
        right: bool = false,
        up: bool = false,
        down: bool = false,
        _padding: u28 = 0,
    };
};

/// This is a single parameter for the terminal cell shader.
pub const CellText = extern struct {
    glyph_pos: [2]u32 align(8) = .{ 0, 0 },
    glyph_size: [2]u32 align(8) = .{ 0, 0 },
    bearings: [2]i16 align(4) = .{ 0, 0 },
    grid_pos: [2]u16 align(4),
    color: [4]u8 align(4),
    atlas: Atlas align(1),
    bools: packed struct(u8) {
        no_min_contrast: bool = false,
        is_cursor_glyph: bool = false,
        _padding: u6 = 0,
    } align(1) = .{},

    pub const Atlas = enum(u8) {
        grayscale = 0,
        color = 1,
    };
};

/// This is a single parameter for the cell bg shader.
pub const CellBg = [4]u8;

/// Single parameter for the image shader. See shader for field details.
pub const Image = extern struct {
    grid_pos: [2]f32 align(8),
    cell_offset: [2]f32 align(8),
    source_rect: [4]f32 align(16),
    dest_size: [2]f32 align(8),
};

/// Single parameter for the bg image shader.
pub const BgImage = extern struct {
    opacity: f32 align(4),
    info: Info align(1),

    pub const Info = packed struct(u8) {
        position: Position,
        fit: Fit,
        repeat: bool,
        _padding: u1 = 0,

        pub const Position = enum(u4) {
            tl = 0,
            tc = 1,
            tr = 2,
            ml = 3,
            mc = 4,
            mr = 5,
            bl = 6,
            bc = 7,
            br = 8,
        };

        pub const Fit = enum(u2) {
            contain = 0,
            cover = 1,
            stretch = 2,
            none = 3,
        };
    };
};

/// SPIRV-Cross reflection of the built-in shader module.
const Reflection = struct {
    const c = @import("spirv_cross").c;

    ctx: c.spvc_context,
    compiler: c.spvc_compiler,

    fn init() !Reflection {
        var ctx: c.spvc_context = undefined;
        try check(c.spvc_context_create(&ctx));
        errdefer c.spvc_context_destroy(ctx);

        var ir: c.spvc_parsed_ir = undefined;
        try check(c.spvc_context_parse_spirv(ctx, @ptrCast(words.ptr), words.len, &ir));

        var compiler: c.spvc_compiler = undefined;
        try check(c.spvc_context_create_compiler(
            ctx,
            c.SPVC_BACKEND_NONE,
            ir,
            c.SPVC_CAPTURE_MODE_TAKE_OWNERSHIP,
            &compiler,
        ));

        return .{ .ctx = ctx, .compiler = compiler };
    }

    fn deinit(self: *const Reflection) void {
        c.spvc_context_destroy(self.ctx);
    }

    fn check(result: c.spvc_result) !void {
        if (result != c.SPVC_SUCCESS) return error.SpvcFailed;
    }

    /// The resources of the given type that an entry point uses.
    fn resources(
        self: *const Reflection,
        entry_point: EntryPoint,
        kind: c.spvc_resource_type,
    ) ![]const c.spvc_reflected_resource {
        try check(c.spvc_compiler_set_entry_point(
            self.compiler,
            @tagName(entry_point),
            entry_point.stage(),
        ));

        var all: c.spvc_resources = undefined;
        try check(c.spvc_compiler_create_shader_resources(self.compiler, &all));
        var list: [*c]const c.spvc_reflected_resource = undefined;
        var len: usize = 0;
        try check(c.spvc_resources_get_resource_list_for_type(all, kind, &list, &len));
        return if (len == 0) &.{} else list[0..len];
    }
};

/// Every entry point that the built-in shader module must have.
const EntryPoint = enum {
    full_screen_vertex,
    bg_color_fragment,
    bg_image_vertex,
    bg_image_fragment,
    cell_bg_fragment,
    cell_text_vertex,
    cell_text_fragment,
    image_vertex,
    image_fragment,

    fn stage(self: EntryPoint) Reflection.c.SpvExecutionModel {
        return if (std.mem.endsWith(u8, @tagName(self), "_vertex"))
            Reflection.c.SpvExecutionModelVertex
        else
            Reflection.c.SpvExecutionModelFragment;
    }
};

/// The built-in shader module as SPIR-V words.
const words: []const u32 = @ptrCast(&module);

/// Iterates over the instructions of the built-in shader module, for the
/// things that SPIRV-Cross can't reflect.
const Instructions = struct {
    /// Skips the module header.
    rest: []const u32 = words[5..],

    const Instruction = struct {
        op: u16,
        operands: []const u32,
    };

    // The parts of the SPIR-V specification that the tests need.
    const op_load = 61;
    const op_constant = 43;
    const op_variable = 59;
    const op_access_chain = 65;
    const op_member_decorate = 72;
    const op_transpose = 84;
    const op_vector_times_matrix = 144;
    const op_matrix_times_vector = 145;
    const op_bitwise_and = 199;
    const storage_class_uniform = 2;
    const decoration_row_major = 4;
    const decoration_col_major = 5;

    fn next(self: *Instructions) ?Instruction {
        if (self.rest.len == 0) return null;
        const len = self.rest[0] >> 16;
        defer self.rest = self.rest[len..];
        return .{
            .op = @truncate(self.rest[0]),
            .operands = self.rest[1..len],
        };
    }
};

test "shader module is valid for Vulkan 1.3" {
    const testing = std.testing;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "ghostty.spv", .data = &module });

    const result = std.process.run(testing.allocator, testing.io, .{
        .argv = &.{ "spirv-val", "--target-env", "vulkan1.3", "ghostty.spv" },
        .cwd = .{ .dir = tmp.dir },
    }) catch |err| switch (err) {
        // SPIRV-Tools isn't installed.
        error.FileNotFound => return error.SkipZigTest,
        else => return err,
    };
    defer testing.allocator.free(result.stdout);
    defer testing.allocator.free(result.stderr);

    try testing.expectEqualStrings("", result.stderr);
    try testing.expectEqual(std.process.Child.Term{ .exited = 0 }, result.term);
}

test "shader module entry points" {
    const testing = std.testing;
    const c = Reflection.c;

    const reflection: Reflection = try .init();
    defer reflection.deinit();

    var list: [*c]const c.spvc_entry_point = undefined;
    var len: usize = 0;
    try Reflection.check(c.spvc_compiler_get_entry_points(reflection.compiler, &list, &len));

    var expected: std.EnumSet(EntryPoint) = .full;
    for (list[0..len]) |actual| {
        const name = std.mem.span(actual.name);
        errdefer std.debug.print("entry point: {s}\n", .{name});
        const entry_point = std.meta.stringToEnum(EntryPoint, name) orelse
            return error.TestUnexpectedResult;
        try testing.expectEqual(entry_point.stage(), actual.execution_model);
        try testing.expect(expected.contains(entry_point));
        expected.remove(entry_point);
    }
    try testing.expectEqual(0, expected.count());
}

test "shader module needs no optional device features" {
    const c = Reflection.c;

    const reflection: Reflection = try .init();
    defer reflection.deinit();

    var list: [*c]const c.SpvCapability = undefined;
    var len: usize = 0;
    try Reflection.check(c.spvc_compiler_get_declared_capabilities(reflection.compiler, &list, &len));

    // Every Vulkan device supports these. Others may need a feature that we
    // don't enable. SV_VertexID, for example, adds DrawParameters.
    for (list[0..len]) |capability| switch (capability) {
        c.SpvCapabilityShader, c.SpvCapabilityImageQuery => {},
        else => {
            std.debug.print("unexpected capability: {d}\n", .{capability});
            return error.TestUnexpectedResult;
        },
    };
}

test "shader bindings match Binding" {
    const testing = std.testing;
    const c = Reflection.c;

    const reflection: Reflection = try .init();
    defer reflection.deinit();

    var unused: std.EnumSet(Binding) = .full;
    for (std.enums.values(EntryPoint)) |entry_point| for ([_]c.spvc_resource_type{
        c.SPVC_RESOURCE_TYPE_UNIFORM_BUFFER,
        c.SPVC_RESOURCE_TYPE_STORAGE_BUFFER,
        c.SPVC_RESOURCE_TYPE_SAMPLED_IMAGE,
    }) |kind| for (try reflection.resources(entry_point, kind)) |resource| {
        // The name of the resource itself is the name of its type for buffers.
        const name = std.mem.span(c.spvc_compiler_get_name(reflection.compiler, resource.id));
        errdefer std.debug.print("{t}: {s}\n", .{ entry_point, name });

        const binding = std.meta.stringToEnum(Binding, name) orelse
            return error.TestUnexpectedResult;
        try testing.expectEqual(@as(c.spvc_resource_type, switch (binding) {
            .uniforms => c.SPVC_RESOURCE_TYPE_UNIFORM_BUFFER,
            .bg_cells => c.SPVC_RESOURCE_TYPE_STORAGE_BUFFER,
            .image_texture,
            .atlas_grayscale,
            .atlas_color,
            => c.SPVC_RESOURCE_TYPE_SAMPLED_IMAGE,
        }), kind);
        try testing.expectEqual(@backingInt(binding), c.spvc_compiler_get_decoration(
            reflection.compiler,
            resource.id,
            c.SpvDecorationBinding,
        ));
        try testing.expectEqual(0, c.spvc_compiler_get_decoration(
            reflection.compiler,
            resource.id,
            c.SpvDecorationDescriptorSet,
        ));
        unused.remove(binding);
    };
    try testing.expectEqual(0, unused.count());
}

test "shader uniform layout matches Uniforms" {
    const testing = std.testing;
    const c = Reflection.c;

    const reflection: Reflection = try .init();
    defer reflection.deinit();

    const id = (try reflection.resources(.cell_text_vertex, c.SPVC_RESOURCE_TYPE_UNIFORM_BUFFER))[0].base_type_id;
    const typ = c.spvc_compiler_get_type_handle(reflection.compiler, id);
    const info = @typeInfo(Uniforms).@"struct";
    try testing.expectEqual(info.field_names.len, c.spvc_type_get_num_member_types(typ));

    inline for (info.field_names, info.field_types, 0..) |field_name, field_type, i| {
        errdefer std.debug.print("uniform: {s}\n", .{field_name});

        // The shader adds a suffix to the names of packed values.
        const name = std.mem.span(c.spvc_compiler_get_member_name(reflection.compiler, id, i));
        try testing.expect(std.mem.startsWith(u8, name, field_name));

        var offset: c_uint = undefined;
        try Reflection.check(c.spvc_compiler_type_struct_member_offset(reflection.compiler, typ, i, &offset));
        try testing.expectEqual(@offsetOf(Uniforms, field_name), offset);

        var size: usize = undefined;
        try Reflection.check(c.spvc_compiler_get_declared_struct_member_size(reflection.compiler, typ, i, &size));
        try testing.expectEqual(@sizeOf(field_type), size);
    }
}

test "shader storage stride matches CellBg" {
    const testing = std.testing;
    const c = Reflection.c;

    const reflection: Reflection = try .init();
    defer reflection.deinit();

    const id = (try reflection.resources(.cell_text_vertex, c.SPVC_RESOURCE_TYPE_STORAGE_BUFFER))[0].base_type_id;
    const typ = c.spvc_compiler_get_type_handle(reflection.compiler, id);
    var stride: c_uint = undefined;
    try Reflection.check(c.spvc_compiler_type_struct_member_array_stride(reflection.compiler, typ, 0, &stride));
    try testing.expectEqual(@sizeOf(CellBg), stride);
}

test "shader vertex inputs match the vertex structs" {
    const testing = std.testing;
    const c = Reflection.c;

    const reflection: Reflection = try .init();
    defer reflection.deinit();

    inline for (.{
        .{ EntryPoint.cell_text_vertex, CellText },
        .{ EntryPoint.image_vertex, Image },
        .{ EntryPoint.bg_image_vertex, BgImage },
    }) |entry| {
        const entry_point, const Vertex = entry;
        errdefer std.debug.print("entry point: {t}\n", .{entry_point});

        const info = @typeInfo(Vertex).@"struct";
        const inputs = try reflection.resources(entry_point, c.SPVC_RESOURCE_TYPE_STAGE_INPUT);
        try testing.expectEqual(info.field_names.len, inputs.len);

        inline for (info.field_names, info.field_types, 0..) |field_name, field_type, location| {
            errdefer std.debug.print("vertex input: {s}\n", .{field_name});
            const input = for (inputs) |input| {
                if (c.spvc_compiler_get_decoration(
                    reflection.compiler,
                    input.id,
                    c.SpvDecorationLocation,
                ) == location) break input;
            } else return error.TestUnexpectedResult;

            // "in.glyph_bools" in the shader is just "bools" in our struct.
            try testing.expect(std.mem.endsWith(u8, std.mem.span(input.name), field_name));

            // Vulkan converts between component widths but not between
            // floats, signed and unsigned integers.
            const Field = switch (@typeInfo(field_type)) {
                .@"struct" => |s| s.backing_integer.?,
                .@"enum" => |e| e.tag_type,
                else => field_type,
            };
            const len, const Component = switch (@typeInfo(Field)) {
                .array => |a| .{ a.len, a.child },
                else => .{ 1, Field },
            };
            const typ = c.spvc_compiler_get_type_handle(reflection.compiler, input.type_id);
            try testing.expectEqual(len, c.spvc_type_get_vector_size(typ));
            try testing.expectEqual(@as(c.spvc_basetype, switch (Component) {
                u8, u16, u32 => c.SPVC_BASETYPE_UINT32,
                i16 => c.SPVC_BASETYPE_INT32,
                f32 => c.SPVC_BASETYPE_FP32,
                else => comptime unreachable,
            }), c.spvc_type_get_basetype(typ));
        }
    }
}

test "shader projection matches math.ortho2d" {
    const testing = std.testing;
    const I = Instructions;

    // How the shaders read the matrix from memory, and which side of the
    // vector they put it on. Slang has its own idea of rows and columns, so
    // neither says much without the other.
    var row_major: ?bool = null;
    var vector_first: ?bool = null;
    var it: I = .{};
    while (it.next()) |inst| switch (inst.op) {
        I.op_member_decorate => switch (inst.operands[2]) {
            I.decoration_row_major => row_major = true,
            I.decoration_col_major => row_major = false,
            else => {},
        },
        I.op_vector_times_matrix, I.op_matrix_times_vector => {
            const value = inst.op == I.op_vector_times_matrix;
            try testing.expectEqual(value, vector_first orelse value);
            vector_first = value;
        },
        // This would undo what we work out from the other two.
        I.op_transpose => return error.TestUnexpectedResult,
        else => {},
    };

    // Do what the shaders do for the corners of an 800x600 screen.
    const matrix: [4][4]f32 = @bitCast(math.ortho2d(0, 800, 600, 0));
    for ([_]struct { [4]f32, [4]f32 }{
        .{ .{ 0, 0, 0, 1 }, .{ -1, 1, 0, 1 } },
        .{ .{ 800, 600, 0, 1 }, .{ 1, -1, 0, 1 } },
    }) |corner| {
        const position, const expected = corner;
        var actual: [4]f32 = @splat(0);
        for (0..4) |i| for (0..4) |j| {
            actual[i] += position[j] * if (row_major.? == vector_first.?)
                matrix[j][i]
            else
                matrix[i][j];
        };
        for (expected, actual) |e, a| try testing.expectApproxEqAbs(e, a, 0.0001);
    }
}

test "shader uniform flags match the packed structs" {
    const testing = std.testing;
    const alloc = testing.allocator;
    const I = Instructions;

    // The value of each constant, and the index of the uniform that each
    // pointer or loaded value refers to.
    var constants: std.AutoHashMapUnmanaged(u32, u32) = .empty;
    defer constants.deinit(alloc);
    var uniforms: std.AutoHashMapUnmanaged(u32, u32) = .empty;
    defer uniforms.deinit(alloc);

    // The bits that the shaders test in each uniform.
    const fields = @typeInfo(Uniforms).@"struct".field_names;
    var tested: [fields.len]u32 = @splat(0);

    var block: ?u32 = null;
    var it: I = .{};
    while (it.next()) |inst| switch (inst.op) {
        I.op_constant => try constants.put(alloc, inst.operands[1], inst.operands[2]),
        I.op_variable => if (inst.operands[2] == I.storage_class_uniform) {
            block = inst.operands[1];
        },
        I.op_access_chain => if (inst.operands[2] == block) {
            try uniforms.put(alloc, inst.operands[1], constants.get(inst.operands[3]).?);
        },
        I.op_load => if (uniforms.get(inst.operands[2])) |index| {
            try uniforms.put(alloc, inst.operands[1], index);
        },
        I.op_bitwise_and => if (uniforms.get(inst.operands[2])) |index| {
            tested[index] |= constants.get(inst.operands[3]).?;
        },
        else => {},
    };

    const Bools = @FieldType(Uniforms, "bools");
    const PaddingExtend = @FieldType(Uniforms, "padding_extend");
    try testing.expectEqual(
        @as(u32, @bitCast(Bools{
            .cursor_wide = true,
            // Only the Metal shaders support Display P3.
            .use_display_p3 = false,
            .use_linear_blending = true,
            .use_linear_correction = true,
        })),
        tested[std.meta.fieldIndex(Uniforms, "bools").?],
    );
    try testing.expectEqual(
        @as(u32, @bitCast(PaddingExtend{
            .left = true,
            .right = true,
            .up = true,
            .down = true,
        })),
        tested[std.meta.fieldIndex(Uniforms, "padding_extend").?],
    );
}
