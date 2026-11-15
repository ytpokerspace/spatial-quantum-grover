#version 300 es
precision highp float;
precision highp sampler3D;

// WebGL2 spatial-inversion Grover phase-oracle pass.
// Render this fragment shader into a floating-point 3D-layer framebuffer.
in vec2 vUV;
out vec4 outState;

uniform sampler3D uState;
uniform vec3 uTargetCoord; // normalized target coordinate in [0,1]^3
uniform float uTargetTolerance; // e.g. half a texel along the largest dimension
uniform int uLayer;
uniform int uDepth;

void main() {
    float z = (float(uLayer) + 0.5) / float(max(uDepth, 1));
    vec3 coord = vec3(vUV, z);
    vec4 amplitude = texture(uState, coord);

    // Center inversion is an involution. Reflecting the target locates the
    // oracle cell in the spatially inverted coordinate frame.
    vec3 invertedTarget = vec3(1.0) - uTargetCoord;
    bool hit = all(lessThanEqual(abs(coord - invertedTarget),
                                 vec3(max(uTargetTolerance, 0.0))));
    outState = hit ? -amplitude : amplitude;
}
