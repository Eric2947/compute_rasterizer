#pragma once

#include <QOpenGLFunctions_4_3_Core>
#include <QMatrix4x4>
#include <QVector3D>
#include <QColor>
#include <QPoint>
#include <vector>
#include <optional>
#include <memory>
#include <string>
#include <cstdint> // For uint32_t

// Data structure for a single point in the C-Scan cloud (Application side)
struct CScanPoint {
    float x, y, z;
    unsigned char r, g, b, a;
};

// GPU-side layout. This must match the GLSL struct EXACTLY.
struct CScanPointGpu {
    float x, y, z;
    uint32_t color; // Packed R,G,B,A
};

// Structure to hold the result of a picking operation
struct PickResult {
    int pointIndex;
    CScanPoint pointData;
};

// A simple Axis-Aligned Bounding Box (AABB)
struct BoundingBox {
    QVector3D min{
        std::numeric_limits<float>::max(),
        std::numeric_limits<float>::max(),
        std::numeric_limits<float>::max()
    };
    QVector3D max{
        std::numeric_limits<float>::lowest(),
        std::numeric_limits<float>::lowest(),
        std::numeric_limits<float>::lowest()
    };

    bool contains(const CScanPoint& p) const {
        return p.x >= min.x() && p.x <= max.x() &&
               p.y >= min.y() && p.y <= max.y() &&
               p.z >= min.z() && p.z <= max.z();
    }
};


class CScanRenderer {
public:
    CScanRenderer();
    ~CScanRenderer();

    // Disable copy and move operations
    CScanRenderer(const CScanRenderer&) = delete;
    CScanRenderer& operator=(const CScanRenderer&) = delete;

    // --- Lifecycle and Initialization ---
    bool initialize(QOpenGLFunctions_4_3_Core* gl, size_t maxPoints);
    void resize(int width, int height);
    void cleanup();

    // --- Data Management ---
    void setPoints(const std::vector<CScanPoint>& points);
    void addPoints(const std::vector<CScanPoint>& newPoints);
    void clearPoints();
    void updatePointAlphasByIndices(const std::vector<int>& indices, unsigned char alpha);
    void updatePointAlphasByRegion(const BoundingBox& box, unsigned char alpha);


    // --- Rendering Control ---
    void setCamera(const QMatrix4x4& view, const QMatrix4x4& projection);
    void render();
    unsigned int getRenderedTextureId() const;

    // --- Feature Control ---
    void enableOutline(bool enable);
    void setOutlineStyle(const QColor& color, float threshold);
    std::optional<PickResult> pick(const QPoint& screenPos);

private:
    // --- Private Helper Methods ---
    bool initShaders();
    bool initBuffers(size_t maxPoints);
    bool initFramebuffers();
    void releaseResources();
    GLuint createShader(const std::string& source, GLenum type);
    GLuint createProgram(const std::string& name, GLuint shader1, GLuint shader2 = 0);
    void drawFullscreenQuad();

    // --- OpenGL Core Members ---
    QOpenGLFunctions_4_3_Core* m_gl = nullptr;

    // --- Rendering State ---
    int m_width = 0;
    int m_height = 0;
    QMatrix4x4 m_viewMatrix;
    QMatrix4x4 m_projectionMatrix;

    // --- Point Data Buffers ---
    GLuint m_pointCloudSSBO = 0;
    size_t m_maxPointCount = 0;
    size_t m_currentPointCount = 0;

    // --- Shader Programs ---
    GLuint m_rasterizerProgram = 0;
    GLuint m_outlineProgram = 0;
    GLuint m_pickProgram = 0;
    GLuint m_alphaUpdateProgram = 0;
    GLuint m_passthroughProgram = 0; // For drawing final texture to screen

    // --- Framebuffer Objects and Textures ---
    GLuint m_renderFBO = 0;         // FBO for compute rasterization output. Not strictly needed but good practice.
    GLuint m_postprocessFBO = 0;    // FBO for the outline post-processing pass.
    GLuint m_colorTexture = 0;      // Texture for the initial color pass.
    GLuint m_depthTexture = 0;      // Texture for the depth buffer.
    GLuint m_finalTexture = 0;      // Texture to hold the final image after post-processing.

    // --- Picking Resources ---
    struct PickResultGpu {
        int pointIndex;
        uint32_t pointDepth; // Use uint32_t to match the `atomicMin` operation in the shader.
    };
    GLuint m_pickResultSSBO = 0;

    // --- Outline Effect ---
    bool m_outlineEnabled = false;
    QColor m_outlineColor = Qt::black;
    float m_outlineThreshold = 0.05f;

    // --- Fullscreen Quad ---
    GLuint m_quadVAO = 0;
    GLuint m_quadVBO = 0;
};