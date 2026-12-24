// The built-in shaders, compiled to a single SPIR-V module at build time
// for the Vulkan renderer (see `src/build/SpirvStep.zig`). OpenGL and Metal
// have their own copies in `glsl/` and `shaders.metal`, so behavior changes
// must be made in all three.

//----------------------------------------------------------------------------//
// Global Uniforms
//----------------------------------------------------------------------------//

struct Uniforms {
    float4x4 projection_matrix;
    float2   screen_size;
    float2   cell_size;
    uint     grid_size_packed_2u16;
    float4   grid_padding;
    PaddingExtend padding_extend;
    float    min_contrast;
    uint     cursor_pos_packed_2u16;
    uint     cursor_color_packed_4u8;
    uint     bg_color_packed_4u8;
    BoolFlags bools;

    bool cursor_wide() {
        return (bools & BoolFlags.CursorWide) != BoolFlags.None;
    }
    bool use_linear_blending() {
        return (bools & BoolFlags.UseLinearBlending) != BoolFlags.None;
    }
    bool use_linear_correction() {
        return (bools & BoolFlags.UseLinearCorrection) != BoolFlags.None;
    }
};

// Slang assigns bindings in declaration order, starting from 0. The Vulkan
// renderer's descriptor set layout depends on this order, and the first two
// must match `shadertoy_prefix.glsl`.
Sampler2D           image_texture;
ConstantBuffer<Uniforms> uniforms;
StructuredBuffer<uint> bg_cells;
Sampler2D           atlas_grayscale;
Sampler2D           atlas_color;

//----------------------------------------------------------------------------//
// Constants / Enums
//----------------------------------------------------------------------------//

// Bools
[Flags]
enum BoolFlags : uint {
    None = 0u,
    CursorWide          = 1u,
    UseDisplayP3        = 2u,
    UseLinearBlending   = 4u,
    UseLinearCorrection = 8u,
};

// Padding extend enum
[Flags]
enum PaddingExtend : uint {
    None = 0u,
    Left  = 1u,
    Right = 2u,
    Up    = 4u,
    Down  = 8u,
};

// Values `atlas` can take.
enum CellTextAtlas : uint {
    Grayscale = 0u,
    Color     = 1u,
};

// Masks for the `glyph_bools` attribute
[Flags]
enum GlyphBools : uint {
    None = 0u,
    NoMinContrast = 1u,
    IsCursorGlyph = 2u,
};

// 4 bits of info.
enum BgImagePosition : uint {
    TopLeft      = 0u,
    TopCenter    = 1u,
    TopRight     = 2u,
    MiddleLeft   = 3u,
    MiddleCenter = 4u,
    MiddleRight  = 5u,
    BottomLeft   = 6u,
    BottomCenter = 7u,
    BottomRight  = 8u,
}

// 2 bits of info, stored shifted left by 4 in the packed `info` attribute.
enum BgImageFit : uint {
    Contain = 0u,
    Cover   = 1u,
    Stretch = 2u,
    None    = 3u,
}

// Masks for the packed `info` attribute in `BgImageVertexIn`: 4 bits of
// position, 2 bits of fit shifted left by 4, and a repeat bit shifted
// left by 6.
static const uint BG_IMAGE_POSITION_MASK = 0b00001111u;
static const uint BG_IMAGE_FIT_MASK      = 0b00110000u;
static const uint BG_IMAGE_REPEAT        = 0b01000000u;

//----------------------------------------------------------------------------//
// Functions for Unpacking Values
//----------------------------------------------------------------------------//
// NOTE: These unpack functions assume little-endian.
//       If this ever becomes a problem... oh dear!

uint4 unpack4u8(uint v) {
    return uint4(
        v & 0xFF,
        (v >> 8) & 0xFF,
        (v >> 16) & 0xFF,
        (v >> 24) & 0xFF
    );
}

uint2 unpack2u16(uint v) {
    return uint2(
        v & 0xFFFF,
        (v >> 16) & 0xFFFF
    );
}

//----------------------------------------------------------------------------//
// Color Functions
//----------------------------------------------------------------------------//

// Converts a color from sRGB gamma encoding to linear.
float4 linearize(float4 srgb) {
    bool3 cutoff = srgb.rgb <= 0.04045;
    float3 lower = srgb.rgb / 12.92;
    float3 higher = pow((srgb.rgb + 0.055) / 1.055, float3(2.4));
    srgb.rgb = select(cutoff, lower, higher);
    return srgb;
}
float linearize(float v) {
    return v <= 0.04045 ? v / 12.92 : pow((v + 0.055) / 1.055, 2.4);
}

// Converts a color from linear to sRGB gamma encoding.
float4 unlinearize(float4 linear) {
    bool3 cutoff = linear.rgb <= 0.0031308;
    float3 lower = linear.rgb * 12.92;
    float3 higher = pow(linear.rgb, float3(1.0 / 2.4)) * 1.055 - 0.055;
    linear.rgb = select(cutoff, lower, higher);
    return linear;
}
float unlinearize(float v) {
    return v <= 0.0031308 ? v * 12.92 : pow(v, 1.0 / 2.4) * 1.055 - 0.055;
}

// Compute the luminance of the provided color.
//
// Takes colors in linear RGB space. If your colors are gamma
// encoded, linearize them before using them with this function.
float luminance(float3 color) {
    return dot(color, float3(0.2126f, 0.7152f, 0.0722f));
}

// https://www.w3.org/TR/2008/REC-WCAG20-20081211/#contrast-ratiodef
//
// Takes colors in linear RGB space. If your colors are gamma
// encoded, linearize them before using them with this function.
float contrast_ratio(float3 color1, float3 color2) {
    float l1 = luminance(color1);
    float l2 = luminance(color2);
    return (max(l1, l2) + 0.05f) / (min(l1, l2) + 0.05f);
}

// Return the fg if the contrast ratio is greater than min, otherwise
// return a color that satisfies the contrast ratio. Currently, the color
// is always white or black, whichever has the highest contrast ratio.
//
// Takes colors in linear RGB space. If your colors are gamma
// encoded, linearize them before using them with this function.
float4 contrasted_color(float min_ratio, float4 fg, float4 bg) {
    float ratio = contrast_ratio(fg.rgb, bg.rgb);
    if (ratio < min_ratio) {
        float white_ratio = contrast_ratio(float3(1.0f), bg.rgb);
        float black_ratio = contrast_ratio(float3(0.0f), bg.rgb);
        if (white_ratio > black_ratio) {
            return float4(1.0f);
        } else {
            return float4(0.0f, 0.0f, 0.0f, 1.0f);
        }
    }

    return fg;
}

// Load a 4 byte RGBA non-premultiplied color and linearize
// and convert it as necessary depending on the provided info.
//
// `linear` controls whether the returned color is linear or gamma encoded.
float4 load_color(uint4 in_color, bool linear) {
    // 0 .. 255 -> 0.0 .. 1.0
    float4 color = float4(in_color) / 255.0f;

    // Linearize if necessary.
    if (linear) color = linearize(color);

    // Premultiply our color by its alpha.
    color.rgb *= color.a;

    return color;
}

//----------------------------------------------------------------------------//
// Vertex Helpers
//----------------------------------------------------------------------------//

// Returns the corner of a quad rendered as a 4-vertex triangle strip,
// based on the vertex ID.
//
//   0 --> 1
//   |   .'|
//   |  /  |
//   | L   |
//   2 --> 3
//
// 0 = top-left  (0, 0)
// 1 = top-right (1, 0)
// 2 = bot-left  (0, 1)
// 3 = bot-right (1, 1)
float2 quad_corner(uint vid) {
    return float2(float(vid == 1 || vid == 3), float(vid == 2 || vid == 3));
}

//----------------------------------------------------------------------------//
// Full Screen Vertex Shader
//----------------------------------------------------------------------------//

/// Returns the vertex of a full-screen triangle that, once clipped,
/// covers the entire viewport.
///
///   X <- vid == 0: (-1, -3)
///   |\
///   | \
///   |  \
///   |###\
///   |#+# \ `+` is (0, 0). `#`s are viewport area.
///   |###  \
///   X------X <- vid == 2: (3, 1)
///   ^
///   vid == 1: (-1, 1)
///
/// This is factored out of the `full_screen_vertex` entry point so that
/// other entry points can use it without calling another entry point. Slang
/// currently hangs in its `translateEntryPointInParamToBorrow` pass when one
/// entry point calls another.
float4 full_screen_position(uint vid) {
    return float4(
        (vid == 2) ? 3.0 : -1.0,
        (vid == 0) ? -3.0 : 1.0,
        1.0,
        1.0,
    );
}

// The vertex shaders use `SV_VulkanVertexID` because `SV_VertexID` subtracts
// the base vertex, which needs the `shaderDrawParameters` device feature.
[shader("vertex")]
float4 full_screen_vertex(uint vid : SV_VulkanVertexID) : SV_Position {
    return full_screen_position(vid);
}

//----------------------------------------------------------------------------//
// GTK export
//----------------------------------------------------------------------------//

[shader("fragment")]
float4 export_fragment(float4 position : SV_Position) : SV_Target {
    // Sampling decodes the sRGB target. GTK expects premultiplication after
    // encoding, so write the converted bytes directly to the UNORM view.
    float4 c = image_texture.Load(int3(position.xy, 0));
    // Quantization or a custom shader can leave a channel above alpha.
    return c.a == 0.0 ? float4(0.0) : unlinearize(min(c / c.a, 1.0)) * c.a;
}

//----------------------------------------------------------------------------//
// Background Color Shader
//----------------------------------------------------------------------------//

[shader("fragment")]
float4 bg_color_fragment(float4 in : SV_Position) : SV_Target {
    return load_color(
        unpack4u8(uniforms.bg_color_packed_4u8),
        uniforms.use_linear_blending()
    );
}

//----------------------------------------------------------------------------//
// Background Image Shader
//----------------------------------------------------------------------------//

// Vertex input attributes don't need explicit ATTR semantics: Slang assigns
// attribute locations in field declaration order. This must match the field
// order of the corresponding vertex attribute structs in the renderer's
// `shaders.zig`, which also assigns attribute indices in field order.
struct BgImageVertexIn {
    float  opacity;
    uint   info;
};

struct BgImageVertexOut {
    float4 position  : SV_Position;
    nointerpolation float4 bg_color;
    nointerpolation float2 offset;
    nointerpolation float2 scale;
    nointerpolation float  opacity;
    nointerpolation uint   repeat;
};

[shader("vertex")]
BgImageVertexOut bg_image_vertex(
    uint vid : SV_VulkanVertexID,
    BgImageVertexIn in
) {
    BgImageVertexOut out;
    out.position = full_screen_position(vid);
    out.opacity = in.opacity;
    out.repeat = in.info & BG_IMAGE_REPEAT;

    float2 screen_size = uniforms.screen_size;
    uint tex_w, tex_h;
    image_texture.GetDimensions(tex_w, tex_h);
    float2 tex_size = float2(float(tex_w), float(tex_h));

    float2 dest_size = tex_size;
    BgImageFit fit = BgImageFit((in.info & BG_IMAGE_FIT_MASK) >> 4);
    switch (fit) {
        // For `contain` we scale by a factor that makes the image
        // width match the screen width or makes the image height
        // match the screen height, whichever is smaller.
        case BgImageFit.Contain: {
            float scale = min(screen_size.x / tex_size.x, screen_size.y / tex_size.y);
            dest_size = tex_size * scale;
        } break;

        // For `cover` we scale by a factor that makes the image
        // width match the screen width or makes the image height
        // match the screen height, whichever is larger.
        case BgImageFit.Cover: {
            float scale = max(screen_size.x / tex_size.x, screen_size.y / tex_size.y);
            dest_size = tex_size * scale;
        } break;

        // For `stretch` we stretch the image to the size of
        // the screen without worrying about aspect ratio.
        case BgImageFit.Stretch: {
            dest_size = screen_size;
        } break;

        // For `none` we just use the original texture size.
        case BgImageFit.None: {
            dest_size = tex_size;
        } break;
    }

    float2 start = float2(0.0);
    float2 end = screen_size - dest_size;
    float2 mid = end / float2(2.0);

    float2 dest_offset = mid;
    BgImagePosition img_position = BgImagePosition(in.info & BG_IMAGE_POSITION_MASK);
    switch (img_position) {
        case BgImagePosition.TopLeft:      dest_offset = float2(start.x, start.y); break;
        case BgImagePosition.TopCenter:    dest_offset = float2(mid.x, start.y); break;
        case BgImagePosition.TopRight:     dest_offset = float2(end.x, start.y); break;
        case BgImagePosition.MiddleLeft:   dest_offset = float2(start.x, mid.y); break;
        case BgImagePosition.MiddleCenter: dest_offset = float2(mid.x, mid.y); break;
        case BgImagePosition.MiddleRight:  dest_offset = float2(end.x, mid.y); break;
        case BgImagePosition.BottomLeft:   dest_offset = float2(start.x, end.y); break;
        case BgImagePosition.BottomCenter: dest_offset = float2(mid.x, end.y); break;
        case BgImagePosition.BottomRight:  dest_offset = float2(end.x, end.y); break;
    }

    out.offset = dest_offset;
    out.scale = tex_size / dest_size;

    // We load a fully opaque version of the bg color and combine it with
    // the alpha separately, because we need these as separate values in
    // the fragment shader.
    uint4 u_bg_color = unpack4u8(uniforms.bg_color_packed_4u8);
    out.bg_color = float4(load_color(
        uint4(u_bg_color.rgb, 255),
        uniforms.use_linear_blending()
    ).rgb, float(u_bg_color.a) / 255.0);
    return out;
}

[shader("fragment")]
float4 bg_image_fragment(BgImageVertexOut in) : SV_Target {
    // Our texture coordinate is based on the screen position, offset by the
    // dest rect origin, and scaled by the ratio between the dest rect size
    // and the original texture size, which effectively scales the original
    // size of the texture to the dest rect size.
    float2 tex_coord = (in.position.xy - in.offset) * in.scale;

    uint  tex_w, tex_h;
    image_texture.GetDimensions(tex_w, tex_h);
    float2 tex_size = float2(float(tex_w), float(tex_h));

    // If we need to repeat the texture, wrap the coordinates.
    if (in.repeat != 0u) {
        tex_coord = fmod(fmod(tex_coord, tex_size) + tex_size, tex_size);
    }

    float4 rgba;
    // If we're out of bounds, we have no color,
    // otherwise we sample the texture for it.
    if (any(tex_coord < float2(0.0)) || any(tex_coord > tex_size)) {
        rgba = float4(0.0);
    } else {
        // We divide by the texture size to normalize for sampling. The
        // level is explicit because derivatives, which would determine
        // it, are undefined in a branch that not all pixels take.
        rgba = image_texture.SampleLevel(tex_coord / tex_size, 0);

        if (!uniforms.use_linear_blending()) {
            rgba = unlinearize(rgba);
        }

        rgba.rgb *= rgba.a;
    }

    // Multiply it by the configured opacity, but cap it at
    // the value that will make it fully opaque relative to
    // the background color alpha, so it isn't overexposed.
    rgba *= min(in.opacity, 1.0 / in.bg_color.a);

    // Blend it on to a fully opaque version of the background color.
    rgba += max(float4(0.0), float4(in.bg_color.rgb, 1.0) * float4(1.0 - rgba.a));

    // Multiply everything by the background color alpha.
    rgba *= in.bg_color.a;

    return rgba;
}

//----------------------------------------------------------------------------//
// Cell Background Shader
//----------------------------------------------------------------------------//

[shader("fragment")]
float4 cell_bg_fragment(float4 in : SV_Position) : SV_Target {
    uint2 grid_size = unpack2u16(uniforms.grid_size_packed_2u16);
    int2 grid_pos = int2(floor((in.xy - uniforms.grid_padding.wx) / uniforms.cell_size));

    float4 bg = float4(0.0);

    // Clamp x position, extends edge bg colors in to padding on sides.
    if (grid_pos.x < 0) {
        if ((uniforms.padding_extend & PaddingExtend.Left) != PaddingExtend.None) {
            grid_pos.x = 0;
        } else {
            return bg;
        }
    } else if (grid_pos.x > int(grid_size.x) - 1) {
        if ((uniforms.padding_extend & PaddingExtend.Right) != PaddingExtend.None) {
            grid_pos.x = int(grid_size.x) - 1;
        } else {
            return bg;
        }
    }

    // Clamp y position if we should extend, otherwise discard if out of bounds.
    if (grid_pos.y < 0) {
        if ((uniforms.padding_extend & PaddingExtend.Up) != PaddingExtend.None) {
            grid_pos.y = 0;
        } else {
            return bg;
        }
    } else if (grid_pos.y > int(grid_size.y) - 1) {
        if ((uniforms.padding_extend & PaddingExtend.Down) != PaddingExtend.None) {
            grid_pos.y = int(grid_size.y) - 1;
        } else {
            return bg;
        }
    }

    // Load the color for the cell.
    uint packed = bg_cells[grid_pos.y * int(grid_size.x) + grid_pos.x];
    uint4 cell_color = unpack4u8(packed);

    return load_color(cell_color, uniforms.use_linear_blending());
}

//----------------------------------------------------------------------------//
// Cell Text Shader
//----------------------------------------------------------------------------//

struct CellTextVertexIn {
    // The position of the glyph in the texture (x, y)
    uint2  glyph_pos;
    // The size of the glyph in the texture (w, h)
    uint2  glyph_size;
    // The left and top bearings for the glyph (x, y)
    int2   bearings;
    // The grid coordinates (x, y) where x < columns and y < rows
    uint2  grid_pos;
    // The color of the rendered text glyph.
    uint4  color;
    // Which atlas this glyph is in.
    uint   atlas;
    // Misc glyph properties.
    uint   glyph_bools;
};

struct CellTextVertexOut {
    float4 position : SV_Position;
    nointerpolation uint   atlas;
    nointerpolation float4 color;
    nointerpolation float4 bg_color;
    float2 tex_coord;
};

[shader("vertex")]
CellTextVertexOut cell_text_vertex(
    uint vid : SV_VulkanVertexID,
    CellTextVertexIn in
) {
    uint2 grid_size = unpack2u16(uniforms.grid_size_packed_2u16);
    uint2 cursor_pos = unpack2u16(uniforms.cursor_pos_packed_2u16);
    GlyphBools glyph_bools = GlyphBools(in.glyph_bools);

    // Convert the grid x, y into world space x, y by accounting for cell size
    float2 cell_pos = uniforms.cell_size * float2(in.grid_pos);

    float2 corner = quad_corner(vid);

    CellTextVertexOut out;
    out.atlas = in.atlas;

    //              === Grid Cell ===
    //      +X
    // 0,0--...->
    //   |
    //   . offset.x = bearings.x
    // +Y.               .|.
    //   .               | |
    //   |   cell_pos -> +-------+   _.
    //   v             ._|       |_. _|- offset.y = cell_size.y - bearings.y
    //                 | | .###. | |
    //                 | | #...# | |
    //   glyph_size.y -+ | ##### | |
    //                 | | #.... | +- bearings.y
    //                 |_| .#### | |
    //                   |       |_|
    //                   +-------+
    //                     |_._|
    //                       |
    //                  glyph_size.x
    //
    // In order to get the top left of the glyph, we compute an offset based on
    // the bearings. The Y bearing is the distance from the bottom of the cell
    // to the top of the glyph, so we subtract it from the cell height to get
    // the y offset. The X bearing is the distance from the left of the cell
    // to the left of the glyph, so it works as the x offset directly.

    float2 size = float2(in.glyph_size);
    float2 offset = float2(in.bearings);

    offset.y = uniforms.cell_size.y - offset.y;

    // Calculate the final position of the cell which uses our glyph size
    // and glyph offset to create the correct bounding box for the glyph.
    cell_pos = cell_pos + size * corner + offset;
    out.position = mul(uniforms.projection_matrix,
                       float4(cell_pos.x, cell_pos.y, 0.0f, 1.0f));

    // Calculate the texture coordinate in pixels. This is NOT normalized
    // (between 0.0 and 1.0), and does not need to be, since the fragment
    // shader loads the texel at this position without sampling.
    out.tex_coord = float2(in.glyph_pos) + float2(in.glyph_size) * corner;

    // Get our color. We always fetch a linearized version to
    // make it easier to handle minimum contrast calculations.
    out.color = load_color(in.color, true);
    // Get the BG color
    out.bg_color = load_color(
            unpack4u8(bg_cells[int(in.grid_pos.y) * int(grid_size.x) + int(in.grid_pos.x)]),
            true
        );
    // Blend it with the global bg color
    float4 global_bg = load_color(
            unpack4u8(uniforms.bg_color_packed_4u8),
            true
        );
    out.bg_color += global_bg * float4(1.0 - out.bg_color.a);

    // If we have a minimum contrast, we need to check if we need to
    // change the color of the text to ensure it has enough contrast
    // with the background.
    if (uniforms.min_contrast > 1.0f && (glyph_bools & GlyphBools.NoMinContrast) == GlyphBools.None) {
        // Ensure our minimum contrast
        out.color = contrasted_color(uniforms.min_contrast, out.color, out.bg_color);
    }

    // Check if current position is under cursor (including wide cursor)
    bool is_cursor_pos = ((in.grid_pos.x == cursor_pos.x) || (uniforms.cursor_wide() && (in.grid_pos.x == (cursor_pos.x + 1u)))) && (in.grid_pos.y == cursor_pos.y);

    // If this cell is the cursor cell, but we're not processing
    // the cursor glyph itself, then we need to change the color.
    if ((glyph_bools & GlyphBools.IsCursorGlyph) == GlyphBools.None && is_cursor_pos) {
        // Like above, the fragment shader expects a linear color.
        out.color = load_color(unpack4u8(uniforms.cursor_color_packed_4u8), true);
    }

    return out;
}

[shader("fragment")]
float4 cell_text_fragment(CellTextVertexOut in) : SV_Target {
    switch (in.atlas) {
        default:
        case CellTextAtlas.Grayscale:
        {
            // Our input color is always linear.
            float4 color = in.color;

            // If we're not doing linear blending, then we need to
            // re-apply the gamma encoding to our color manually.
            //
            // Since the alpha is premultiplied, we need to divide
            // it out before unlinearizing and re-multiply it after.
            if (!uniforms.use_linear_blending() && color.a > 0.0) {
                color.rgb /= color.a;
                color = unlinearize(color);
                color.rgb *= color.a;
            }

            // Fetch our alpha mask for this pixel.
            float a = atlas_grayscale.Load(int3(int2(in.tex_coord), 0)).r;

            // Linear blending weight correction corrects the alpha value to
            // produce blending results which match gamma-incorrect blending.
            if (uniforms.use_linear_correction()) {
                // Short explanation of how this works:
                //
                // We get the luminances of the foreground and background colors,
                // and then unlinearize them and perform blending on them. This
                // gives us our desired luminance, which we derive our new alpha
                // value from by mapping the range [bg_l, fg_l] to [0, 1], since
                // our final blend will be a linear interpolation from bg to fg.
                //
                // This yields virtually identical results for grayscale blending,
                // and very similar but non-identical results for color blending.
                float4 bg = in.bg_color;
                float fg_l = luminance(color.rgb);
                float bg_l = luminance(bg.rgb);
                // To avoid numbers going haywire, we don't apply correction
                // when the bg and fg luminances are within 0.001 of each other.
                if (abs(fg_l - bg_l) > 0.001) {
                    float blend_l = linearize(lerp(unlinearize(bg_l), unlinearize(fg_l), a));
                    a = clamp((blend_l - bg_l) / (fg_l - bg_l), 0.0, 1.0);
                }
            }

            // Multiply our whole color by the alpha mask.
            // Since we use premultiplied alpha, this is
            // the correct way to apply the mask.
            color *= a;

            return color;
        }

        case CellTextAtlas.Color:
        {
            float4 color = atlas_color.Load(int3(int2(in.tex_coord), 0));

            // `src/font/face/freetype.zig` has a `renderGlyph()` that requests
            // sRGB with premultiplied alpha.
            // This is the FT_PIXEL_MODE_BGRA representation documented at
            // https://freetype.org/freetype2/docs/reference/ft2-basic_types.html#ft_pixel_mode
            // To linearly blend, we need to decode this to premultiplied linear RGB
            if (uniforms.use_linear_blending() && color.a > 0.0) {
                color.rgb /= color.a;
                color = linearize(color);
                color.rgb *= color.a;
            }

            return color;
        }
    }
}

//----------------------------------------------------------------------------//
// Image Shader
//----------------------------------------------------------------------------//

struct ImageVertexIn {
    float2 grid_pos;
    float2 cell_offset;
    float4 source_rect;
    float2 dest_size;
};

struct ImageVertexOut {
    float4 position  : SV_Position;
    float2 tex_coord;
};

[shader("vertex")]
ImageVertexOut image_vertex(
    uint vid : SV_VulkanVertexID,
    ImageVertexIn in
) {
    float2 corner = quad_corner(vid);

    // The texture coordinates start at our source x/y
    // and add the width/height depending on the corner.
    float2 tex_coord = in.source_rect.xy;
    tex_coord += in.source_rect.zw * corner;

    // Normalize the coordinates.
    uint  tex_w, tex_h;
    image_texture.GetDimensions(tex_w, tex_h);
    tex_coord /= float2(float(tex_w), float(tex_h));

    ImageVertexOut out;

    // The position of our image starts at the top-left of the grid cell and
    // adds the source rect width/height components.
    float2 image_pos = (uniforms.cell_size * in.grid_pos) + in.cell_offset;
    image_pos += in.dest_size * corner;

    out.position = mul(uniforms.projection_matrix,
                       float4(image_pos.xy, 0.0, 1.0));
    out.tex_coord = tex_coord;
    return out;
}

[shader("fragment")]
float4 image_fragment(ImageVertexOut in) : SV_Target {
    float4 rgba = image_texture.Sample(in.tex_coord);

    if (!uniforms.use_linear_blending()) {
        rgba = unlinearize(rgba);
    }

    rgba.rgb *= rgba.a;
    return rgba;
}
