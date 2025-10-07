#include "CScanRenderer.h"
#include <stdexcept>
#include <iostream>
#include <limits>
#include <cstdint>


// --- GLSL Shader Code ---
// By embedding the shaders here, we avoid runtime file I/O and keep the renderer self-contained.

// Rasterizer Compute Shader
const char* RASTERIZER_CS = R"GLSL(
#version 430 core

struct CScanPoint {
    vec3 pos;
    uint color; // Packed color (R,G,B,A in 8-bit components)
};

layout(std430, binding = 0) buffer readonly PointCloudBuffer {
    CScanPoint points[];
};

layout(rgba8, binding = 1) uniform writeonly image2D destImage;
layout(r32f, binding = 2) uniform writeonly image2D depthImage;

uniform mat4 viewMatrix;
uniform mat4 projectionMatrix;
uniform vec2 viewportSize;
uniform float pointSize;

layout (local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

vec4 unpackColor(uint packedColor) {
    float r = float((packedColor >> 0) & 0xFF) / 255.0;
    float g = float((packedColor >> 8) & 0xFF) / 255.0;
    float b = float((packedColor >> 16) & 0xFF) / 255.0;
    float a = float((packedColor >> 24) & 0xFF) / 255.0;
    return vec4(r, g, b, a);
}

void main() {
    uint index = gl_GlobalInvocationID.x;
    if (index >= points.length()) {
        return;
    }

    CScanPoint p = points[index];
    vec4 clipPos = projectionMatrix * viewMatrix * vec4(p.pos, 1.0);

    if (clipPos.w <= 0.0) {
        return;
    }
    vec3 ndc = clipPos.xyz / clipPos.w;
    if (abs(ndc.x) > 1.0 || abs(ndc.y) > 1.0) {
        return;
    }

    vec2 screenPos = (ndc.xy * 0.5 + 0.5) * viewportSize;
    float depth = ndc.z * 0.5 + 0.5;
    vec4 color = unpackColor(p.color);

    // Discard transparent points from the main rasterization pass
    if (color.a == 0.0) {
        return;
    }

    float radius = pointSize * 0.5;
    int iRadius = int(ceil(radius));

    for (int y = -iRadius; y <= iRadius; ++y) {
        for (int x = -iRadius; x <= iRadius; ++x) {
            if (length(vec2(x, y)) > radius) continue;

            ivec2 currentPixel = ivec2(screenPos) + ivec2(x, y);
            if (any(lessThan(currentPixel, ivec2(0))) || any(greaterThanEqual(currentPixel, ivec2(viewportSize)))) {
                continue;
            }

            uint newDepthUint = floatBitsToUint(depth);
            uint oldDepthUint = imageAtomicMin(depthImage, currentPixel, newDepthUint);

            if (newDepthUint <= oldDepthUint) {
                imageStore(destImage, currentPixel, color);
            }
        }
    }
}
)GLSL";

// Outline Post-Processing Fragment Shader
const char* OUTLINE_FRAG = R"GLSL(
#version 430 core
out vec4 FragColor;
in vec2 TexCoords;

uniform sampler2D colorTexture;
uniform sampler2D depthTexture;
uniform vec3 outlineColor;
uniform float outlineThreshold;

void main() {
    vec4 originalColor = texture(colorTexture, TexCoords);
    float centerDepth = texture(depthTexture, TexCoords).r;

    if (centerDepth >= 1.0) { // Don't outline background
        FragColor = originalColor;
        return;
    }

    vec2 texelSize = 1.0 / vec2(textureSize(depthTexture, 0));
    float maxDepthDiff = 0.0;

    for(int x = -1; x <= 1; x++) {
        for(int y = -1; y <= 1; y++) {
            if(x == 0 && y == 0) continue;
            vec2 offset = TexCoords + vec2(x,y) * texelSize;
            float sampleDepth = texture(depthTexture, offset).r;
            if(sampleDepth < 1.0) { // only compare with foreground pixels
                 maxDepthDiff = max(maxDepthDiff, abs(centerDepth - sampleDepth));
            }
        }
    }

    if (maxDepthDiff > outlineThreshold) {
        FragColor = vec4(outlineColor, originalColor.a);
    } else {
        FragColor = originalColor;
    }
}
)GLSL";

// GPU Picking Compute Shader
const char* PICK_CS = R"GLSL(
#version 430 core

struct CScanPoint {
    vec3 pos;
    uint color;
};

struct PickResultGpu {
    int pointIndex;
    uint pointDepth; // Use uint for atomic operations, corresponds to uint32_t in C++
};

layout(std430, binding = 0) buffer readonly PointCloudBuffer {
    CScanPoint points[];
};

layout(std430, binding = 1) buffer PickResultBuffer {
    PickResultGpu result;
};

uniform mat4 viewMatrix;
uniform mat4 projectionMatrix;
uniform vec2 viewportSize;
uniform vec2 pickPosition; // Mouse coords
uniform float pickRadius;

layout (local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

void main() {
    uint index = gl_GlobalInvocationID.x;
    if (index >= points.length()) {
        return;
    }

    CScanPoint p = points[index];
    vec4 clipPos = projectionMatrix * viewMatrix * vec4(p.pos, 1.0);

    if (clipPos.w <= 0.0) return;
    vec3 ndc = clipPos.xyz / clipPos.w;
    if (abs(ndc.x) > 1.0 || abs(ndc.y) > 1.0) return;

    vec2 screenPos = (ndc.xy * 0.5 + 0.5) * viewportSize;
    if (distance(screenPos, pickPosition) > pickRadius) {
        return;
    }

    float depth = ndc.z * 0.5 + 0.5;
    uint newDepthUint = floatBitsToUint(depth);

    uint oldDepthUint = atomicMin(result.pointDepth, newDepthUint);
    if (newDepthUint < oldDepthUint) {
        atomicExchange(result.pointIndex, int(index));
    }
}
)GLSL";

// Alpha Update Compute Shader
const char* ALPHA_UPDATE_CS = R"GLSL(
#version 430 core
struct CScanPoint {
    vec3 pos;
    uint color;
};
layout(std430, binding = 0) buffer PointCloudBuffer {
    CScanPoint points[];
};
layout(std430, binding = 1) buffer readonly IndexBuffer {
    int indices[];
};
uniform vec3 boxMin;
uniform vec3 boxMax;
uniform int updateMode; // 0: by index, 1: by region
uniform uint newAlpha;

layout (local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

void main() {
    if (updateMode == 0) { // By Index
        uint id = gl_GlobalInvocationID.x;
        if (id >= indices.length()) return;
        int pointIdx = indices[id];
        if (pointIdx >= 0 && pointIdx < points.length()) {
            uint packedColor = points[pointIdx].color;
            points[pointIdx].color = (packedColor & 0x00FFFFFF) | (newAlpha << 24);
        }
    } else { // By Region
        uint pointIdx = gl_GlobalInvocationID.x;
        if (pointIdx >= points.length()) return;
        vec3 p = points[pointIdx].pos;
        if (all(greaterThanEqual(p, boxMin)) && all(lessThanEqual(p, boxMax))) {
            uint packedColor = points[pointIdx].color;
            points[pointIdx].color = (packedColor & 0x00FFFFFF) | (newAlpha << 24);
        }
    }
}
)GLSL";

// Fullscreen Quad Vertex Shader
const char* FULLSCREEN_VERT = R"GLSL(
#version 430 core
out vec2 TexCoords;
void main() {
    float x = -1.0 + float((gl_VertexID & 1) << 2);
    float y = -1.0 + float((gl_VertexID & 2) << 1);
    TexCoords.x = (x+1.0)*0.5;
    TexCoords.y = (y+1.0)*0.5;
    gl_Position = vec4(x, y, 0, 1);
}
)GLSL";

// Passthrough Fragment Shader (for final render)
const char* PASSTHROUGH_FRAG = R"GLSL(
#version 430 core
out vec4 FragColor;
in vec2 TexCoords;
uniform sampler2D screenTexture;
void main() {
    FragColor = texture(screenTexture, TexCoords);
}
)GLSL";


CScanRenderer::CScanRenderer() {}

CScanRenderer::~CScanRenderer() {
    // Cleanup should be called explicitly, but this is a safeguard.
    if (m_gl) {
        cleanup();
    }
}

bool CScanRenderer::initialize(QOpenGLFunctions_4_3_Core* gl, size_t maxPoints) {
    if (!gl) return false;
    m_gl = gl;
    m_maxPointCount = maxPoints;

    if (!initShaders()) {
        std::cerr << "Failed to initialize shaders." << std::endl;
        return false;
    }
    if (!initBuffers(maxPoints)) {
        std::cerr << "Failed to initialize buffers." << std::endl;
        return false;
    }
    if (!initFramebuffers()) { // Depends on width/height, might need resize call
         std::cerr << "Failed to initialize framebuffers." << std::endl;
        return false;
    }

    // Fullscreen quad
    m_gl->glGenVertexArrays(1, &m_quadVAO);

    return true;
}

void CScanRenderer::resize(int width, int height) {
    if (width <= 0 || height <= 0 || !m_gl) return;
    m_width = width;
    m_height = height;

    auto createTexture = [&](GLuint& texture, GLenum internalFormat, GLenum format, GLenum type) {
        if (texture) m_gl->glDeleteTextures(1, &texture);
        m_gl->glGenTextures(1, &texture);
        m_gl->glBindTexture(GL_TEXTURE_2D, texture);
        m_gl->glTexImage2D(GL_TEXTURE_2D, 0, internalFormat, m_width, m_height, 0, format, type, nullptr);
        m_gl->glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        m_gl->glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        m_gl->glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        m_gl->glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    };

    // Re-create textures with the new size
    createTexture(m_colorTexture, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE);
    createTexture(m_depthTexture, GL_R32F, GL_RED, GL_FLOAT);
    createTexture(m_finalTexture, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE);

    m_gl->glBindTexture(GL_TEXTURE_2D, 0);
}

void CScanRenderer::cleanup() {
    releaseResources();
}

void CScanRenderer::setPoints(const std::vector<CScanPoint>& points) {
    if (!m_gl) {
        clearPoints();
        return;
    }
    if (points.empty()) {
        clearPoints();
        return;
    }

    m_currentPointCount = std::min(points.size(), m_maxPointCount);

    // Convert to GPU format
    std::vector<CScanPointGpu> gpuPoints;
    gpuPoints.reserve(m_currentPointCount);
    for (size_t i = 0; i < m_currentPointCount; ++i) {
        const auto& p = points[i];
        uint32_t packedColor = (uint32_t(p.a) << 24) | (uint32_t(p.b) << 16) | (uint32_t(p.g) << 8) | uint32_t(p.r);
        gpuPoints.push_back({p.x, p.y, p.z, packedColor});
    }

    m_gl->glBindBuffer(GL_SHADER_STORAGE_BUFFER, m_pointCloudSSBO);
    m_gl->glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, m_currentPointCount * sizeof(CScanPointGpu), gpuPoints.data());
    m_gl->glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
}

void CScanRenderer::addPoints(const std::vector<CScanPoint>& newPoints) {
    if (!m_gl || newPoints.empty()) return;

    size_t spaceLeft = m_maxPointCount - m_currentPointCount;
    size_t pointsToAddCount = std::min(newPoints.size(), spaceLeft);
    if (pointsToAddCount == 0) return;

    // Convert to GPU format
    std::vector<CScanPointGpu> gpuPoints;
    gpuPoints.reserve(pointsToAddCount);
    for (size_t i = 0; i < pointsToAddCount; ++i) {
        const auto& p = newPoints[i];
        uint32_t packedColor = (uint32_t(p.a) << 24) | (uint32_t(p.b) << 16) | (uint32_t(p.g) << 8) | uint32_t(p.r);
        gpuPoints.push_back({p.x, p.y, p.z, packedColor});
    }

    m_gl->glBindBuffer(GL_SHADER_STORAGE_BUFFER, m_pointCloudSSBO);
    m_gl->glBufferSubData(GL_SHADER_STORAGE_BUFFER, m_currentPointCount * sizeof(CScanPointGpu), pointsToAddCount * sizeof(CScanPointGpu), gpuPoints.data());
    m_gl->glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
    m_currentPointCount += pointsToAddCount;
}

void CScanRenderer::clearPoints() {
    m_currentPointCount = 0;
    // No need to clear buffer, we just render 0 points.
}

void CScanRenderer::updatePointAlphasByIndices(const std::vector<int>& indices, unsigned char alpha) {
    if (!m_gl || indices.empty()) return;

    GLuint indicesSSBO;
    m_gl->glGenBuffers(1, &indicesSSBO);
    m_gl->glBindBuffer(GL_SHADER_STORAGE_BUFFER, indicesSSBO);
    m_gl->glBufferData(GL_SHADER_STORAGE_BUFFER, indices.size() * sizeof(int), indices.data(), GL_STATIC_DRAW);

    m_gl->glUseProgram(m_alphaUpdateProgram);
    m_gl->glUniform1i(m_gl->glGetUniformLocation(m_alphaUpdateProgram, "updateMode"), 0);
    m_gl->glUniform1ui(m_gl->glGetUniformLocation(m_alphaUpdateProgram, "newAlpha"), alpha);

    m_gl->glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, m_pointCloudSSBO);
    m_gl->glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, indicesSSBO);

    m_gl->glDispatchCompute((indices.size() + 127) / 128, 1, 1);
    m_gl->glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    m_gl->glDeleteBuffers(1, &indicesSSBO);
}

void CScanRenderer::updatePointAlphasByRegion(const BoundingBox& box, unsigned char alpha) {
    if (!m_gl || m_currentPointCount == 0) return;

    m_gl->glUseProgram(m_alphaUpdateProgram);
    m_gl->glUniform1i(m_gl->glGetUniformLocation(m_alphaUpdateProgram, "updateMode"), 1);
    m_gl->glUniform1ui(m_gl->glGetUniformLocation(m_alphaUpdateProgram, "newAlpha"), alpha);
    m_gl->glUniform3f(m_gl->glGetUniformLocation(m_alphaUpdateProgram, "boxMin"), box.min.x(), box.min.y(), box.min.z());
    m_gl->glUniform3f(m_gl->glGetUniformLocation(m_alphaUpdateProgram, "boxMax"), box.max.x(), box.max.y(), box.max.z());

    m_gl->glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, m_pointCloudSSBO);

    m_gl->glDispatchCompute((m_currentPointCount + 127) / 128, 1, 1);
    m_gl->glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
}


void CScanRenderer::setCamera(const QMatrix4x4& view, const QMatrix4x4& projection) {
    m_viewMatrix = view;
    m_projectionMatrix = projection;
}

void CScanRenderer::render() {
    if (!m_gl || m_width == 0 || m_height == 0 || m_currentPointCount == 0) return;

    // 1. Clear Textures for Rasterization Pass
    float clearColor[] = {0.0f, 0.0f, 0.0f, 0.0f};
    float clearDepth = 1.0f;
    m_gl->glClearTexImage(m_colorTexture, 0, GL_RGBA, GL_FLOAT, clearColor);
    m_gl->glClearTexImage(m_depthTexture, 0, GL_RED, GL_FLOAT, &clearDepth);
    m_gl->glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);

    // 2. Rasterize Points via Compute Shader
    m_gl->glUseProgram(m_rasterizerProgram);
    m_gl->glUniformMatrix4fv(m_gl->glGetUniformLocation(m_rasterizerProgram, "viewMatrix"), 1, GL_FALSE, m_viewMatrix.constData());
    m_gl->glUniformMatrix4fv(m_gl->glGetUniformLocation(m_rasterizerProgram, "projectionMatrix"), 1, GL_FALSE, m_projectionMatrix.constData());
    m_gl->glUniform2f(m_gl->glGetUniformLocation(m_rasterizerProgram, "viewportSize"), m_width, m_height);
    m_gl->glUniform1f(m_gl->glGetUniformLocation(m_rasterizerProgram, "pointSize"), 5.0f);

    m_gl->glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, m_pointCloudSSBO);
    m_gl->glBindImageTexture(1, m_colorTexture, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA8);
    m_gl->glBindImageTexture(2, m_depthTexture, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32F);

    m_gl->glDispatchCompute((m_currentPointCount + 127) / 128, 1, 1);
    m_gl->glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);

    // 3. Post-Processing Pass (Outline)
    GLuint textureToDraw = m_colorTexture;
    if (m_outlineEnabled) {
        m_gl->glBindFramebuffer(GL_FRAMEBUFFER, m_postprocessFBO);
        m_gl->glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, m_finalTexture, 0);
        m_gl->glDrawBuffer(GL_COLOR_ATTACHMENT0);

        m_gl->glViewport(0, 0, m_width, m_height);
        m_gl->glClearColor(0,0,0,0);
        m_gl->glClear(GL_COLOR_BUFFER_BIT);

        m_gl->glUseProgram(m_outlineProgram);
        m_gl->glUniform3f(m_gl->glGetUniformLocation(m_outlineProgram, "outlineColor"), m_outlineColor.redF(), m_outlineColor.greenF(), m_outlineColor.blueF());
        m_gl->glUniform1f(m_gl->glGetUniformLocation(m_outlineProgram, "outlineThreshold"), m_outlineThreshold);

        m_gl->glActiveTexture(GL_TEXTURE0);
        m_gl->glBindTexture(GL_TEXTURE_2D, m_colorTexture);
        m_gl->glUniform1i(m_gl->glGetUniformLocation(m_outlineProgram, "colorTexture"), 0);

        m_gl->glActiveTexture(GL_TEXTURE1);
        m_gl->glBindTexture(GL_TEXTURE_2D, m_depthTexture);
        m_gl->glUniform1i(m_gl->glGetUniformLocation(m_outlineProgram, "depthTexture"), 1);

        drawFullscreenQuad();
        m_gl->glBindFramebuffer(GL_FRAMEBUFFER, 0); // Unbind FBO
        textureToDraw = m_finalTexture;
    }

    // 4. Final render to screen (default framebuffer)
    m_gl->glViewport(0, 0, m_width, m_height);
    m_gl->glUseProgram(m_passthroughProgram);
    m_gl->glActiveTexture(GL_TEXTURE0);
    m_gl->glBindTexture(GL_TEXTURE_2D, textureToDraw);
    m_gl->glUniform1i(m_gl->glGetUniformLocation(m_passthroughProgram, "screenTexture"), 0);

    m_gl->glEnable(GL_BLEND);
    m_gl->glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    drawFullscreenQuad();
    m_gl->glDisable(GL_BLEND);

    m_gl->glBindTexture(GL_TEXTURE_2D, 0);
}

unsigned int CScanRenderer::getRenderedTextureId() const {
    // Return the texture that contains the final, post-processed image
    return m_outlineEnabled ? m_finalTexture : m_colorTexture;
}

void CScanRenderer::enableOutline(bool enable) {
    m_outlineEnabled = enable;
}

void CScanRenderer::setOutlineStyle(const QColor& color, float threshold) {
    m_outlineColor = color;
    m_outlineThreshold = threshold;
}

std::optional<PickResult> CScanRenderer::pick(const QPoint& screenPos) {
    if (!m_gl || m_currentPointCount == 0) return std::nullopt;

    // 1. Reset Pick Result Buffer
    uint32_t depth_1_as_uint;
    float f = 1.0f;
    static_assert(sizeof(float) == sizeof(uint32_t));
    std::memcpy(&depth_1_as_uint, &f, sizeof(float));
    PickResultGpu initialResult = {-1, depth_1_as_uint};

    m_gl->glBindBuffer(GL_SHADER_STORAGE_BUFFER, m_pickResultSSBO);
    m_gl->glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(PickResultGpu), &initialResult);
    m_gl->glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);

    // 2. Dispatch Pick Compute Shader
    m_gl->glUseProgram(m_pickProgram);
    m_gl->glUniformMatrix4fv(m_gl->glGetUniformLocation(m_pickProgram, "viewMatrix"), 1, GL_FALSE, m_viewMatrix.constData());
    m_gl->glUniformMatrix4fv(m_gl->glGetUniformLocation(m_pickProgram, "projectionMatrix"), 1, GL_FALSE, m_projectionMatrix.constData());
    m_gl->glUniform2f(m_gl->glGetUniformLocation(m_pickProgram, "viewportSize"), m_width, m_height);
    m_gl->glUniform2f(m_gl->glGetUniformLocation(m_pickProgram, "pickPosition"), screenPos.x(), m_height - screenPos.y());
    m_gl->glUniform1f(m_gl->glGetUniformLocation(m_pickProgram, "pickRadius"), 10.0f);

    m_gl->glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, m_pointCloudSSBO);
    m_gl->glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, m_pickResultSSBO);

    m_gl->glDispatchCompute((m_currentPointCount + 127) / 128, 1, 1);
    m_gl->glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    // 3. Read back result
    PickResultGpu gpuResult;
    m_gl->glBindBuffer(GL_SHADER_STORAGE_BUFFER, m_pickResultSSBO);
    m_gl->glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(PickResultGpu), &gpuResult);
    m_gl->glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);

    if (gpuResult.pointIndex >= 0) {
        PickResult finalResult;
        finalResult.pointIndex = gpuResult.pointIndex;

        // Read back only the single picked point's data from GPU
        CScanPointGpu pickedPointGpu;
        m_gl->glBindBuffer(GL_SHADER_STORAGE_BUFFER, m_pointCloudSSBO);
        m_gl->glGetBufferSubData(
            GL_SHADER_STORAGE_BUFFER,
            gpuResult.pointIndex * sizeof(CScanPointGpu), // Offset
            sizeof(CScanPointGpu),                      // Size
            &pickedPointGpu                             // Destination
        );
        m_gl->glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);

        // Unpack the data for the application
        finalResult.pointData.x = pickedPointGpu.x;
        finalResult.pointData.y = pickedPointGpu.y;
        finalResult.pointData.z = pickedPointGpu.z;
        finalResult.pointData.r = (pickedPointGpu.color >> 0) & 0xFF;
        finalResult.pointData.g = (pickedPointGpu.color >> 8) & 0xFF;
        finalResult.pointData.b = (pickedPointGpu.color >> 16) & 0xFF;
        finalResult.pointData.a = (pickedPointGpu.color >> 24) & 0xFF;

        return finalResult;
    }

    return std::nullopt;
}

// --- Private Helper Implementations ---

bool CScanRenderer::initShaders() {
    GLuint cs_raster = createShader(RASTERIZER_CS, GL_COMPUTE_SHADER);
    GLuint cs_pick = createShader(PICK_CS, GL_COMPUTE_SHADER);
    GLuint cs_alpha = createShader(ALPHA_UPDATE_CS, GL_COMPUTE_SHADER);
    GLuint vs_full = createShader(FULLSCREEN_VERT, GL_VERTEX_SHADER);
    GLuint fs_out = createShader(OUTLINE_FRAG, GL_FRAGMENT_SHADER);
    GLuint fs_pass = createShader(PASSTHROUGH_FRAG, GL_FRAGMENT_SHADER);

    if (!cs_raster || !cs_pick || !cs_alpha || !vs_full || !fs_out || !fs_pass) return false;

    m_rasterizerProgram = createProgram("Rasterizer", cs_raster);
    m_pickProgram = createProgram("Pick", cs_pick);
    m_alphaUpdateProgram = createProgram("AlphaUpdate", cs_alpha);
    m_outlineProgram = createProgram("Outline", vs_full, fs_out);
    m_passthroughProgram = createProgram("Passthrough", vs_full, fs_pass);

    m_gl->glDeleteShader(cs_raster);
    m_gl->glDeleteShader(cs_pick);
    m_gl->glDeleteShader(cs_alpha);
    m_gl->glDeleteShader(vs_full);
    m_gl->glDeleteShader(fs_out);
    m_gl->glDeleteShader(fs_pass);

    return m_rasterizerProgram && m_pickProgram && m_alphaUpdateProgram && m_outlineProgram && m_passthroughProgram;
}

bool CScanRenderer::initBuffers(size_t maxPoints) {
    // Point Cloud SSBO
    m_gl->glGenBuffers(1, &m_pointCloudSSBO);
    m_gl->glBindBuffer(GL_SHADER_STORAGE_BUFFER, m_pointCloudSSBO);
    m_gl->glBufferData(GL_SHADER_STORAGE_BUFFER, maxPoints * sizeof(CScanPointGpu), nullptr, GL_DYNAMIC_DRAW);

    // Pick Result SSBO
    m_gl->glGenBuffers(1, &m_pickResultSSBO);
    m_gl->glBindBuffer(GL_SHADER_STORAGE_BUFFER, m_pickResultSSBO);
    m_gl->glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(PickResultGpu), nullptr, GL_DYNAMIC_READ);

    m_gl->glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
    return m_pointCloudSSBO != 0 && m_pickResultSSBO != 0;
}

bool CScanRenderer::initFramebuffers() {
    // FBO for post-processing
    m_gl->glGenFramebuffers(1, &m_postprocessFBO);
    return m_postprocessFBO != 0;
}

void CScanRenderer::releaseResources() {
    if (!m_gl) return;
    m_gl->glDeleteProgram(m_rasterizerProgram);
    m_gl->glDeleteProgram(m_outlineProgram);
    m_gl->glDeleteProgram(m_pickProgram);
    m_gl->glDeleteProgram(m_alphaUpdateProgram);
    m_gl->glDeleteProgram(m_passthroughProgram);

    m_gl->glDeleteBuffers(1, &m_pointCloudSSBO);
    m_gl->glDeleteBuffers(1, &m_pickResultSSBO);

    m_gl->glDeleteTextures(1, &m_colorTexture);
    m_gl->glDeleteTextures(1, &m_depthTexture);
    m_gl->glDeleteTextures(1, &m_finalTexture);

    m_gl->glDeleteFramebuffers(1, &m_postprocessFBO);
    m_gl->glDeleteVertexArrays(1, &m_quadVAO);
    m_gl = nullptr;
}

GLuint CScanRenderer::createShader(const std::string& source, GLenum type) {
    GLuint shader = m_gl->glCreateShader(type);
    const char* src = source.c_str();
    m_gl->glShaderSource(shader, 1, &src, nullptr);
    m_gl->glCompileShader(shader);
    GLint status;
    m_gl->glGetShaderiv(shader, GL_COMPILE_STATUS, &status);
    if (status != GL_TRUE) {
        char buffer[512];
        m_gl->glGetShaderInfoLog(shader, 512, nullptr, buffer);
        std::cerr << "Shader Compile Error: " << buffer << std::endl;
        return 0;
    }
    return shader;
}

GLuint CScanRenderer::createProgram(const std::string& name, GLuint shader1, GLuint shader2) {
    GLuint program = m_gl->glCreateProgram();
    m_gl->glAttachShader(program, shader1);
    if (shader2) m_gl->glAttachShader(program, shader2);
    m_gl->glLinkProgram(program);
    GLint status;
    m_gl->glGetProgramiv(program, GL_LINK_STATUS, &status);
    if (status != GL_TRUE) {
        char buffer[512];
        m_gl->glGetProgramInfoLog(program, 512, nullptr, buffer);
        std::cerr << "Program Link Error (" << name << "): " << buffer << std::endl;
        return 0;
    }
    return program;
}

void CScanRenderer::drawFullscreenQuad() {
    m_gl->glBindVertexArray(m_quadVAO);
    m_gl->glDrawArrays(GL_TRIANGLES, 0, 3);
    m_gl->glBindVertexArray(0);
}