#include "common.glsl"

layout(binding = 0) uniform sampler2D frame;
layout(location = 0) out vec4 out_FragColor;

void main() {
    // Flip while copying to the export texture, just like the opaque blit.
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    pixel.y = textureSize(frame, 0).y - 1 - pixel.y;
    vec4 c = texelFetch(frame, pixel, 0);

    // Sampling the sRGB target decodes its linear-premultiplied contents.
    // GTK expects premultiplication in the encoded space instead.
    // Quantization or a custom shader can leave a channel above alpha.
    out_FragColor = c.a == 0.0 ? vec4(0.0) : unlinearize(min(c / c.a, 1.0)) * c.a;
}
