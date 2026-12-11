import CoreImage
import MetalKit
import QuartzCore
import SwiftUI
import os

/// 流体 / 熔岩，按 veil.music 的实际实现移植：
///
/// - 流体（对应 `MacShaders.MESH`）：先把封面重度高斯模糊（sigma ≈ 短边 × 6.4%），
///   再用缓慢网格变形 + 60s 周期旋转去采样，最后饱和度 ×2、亮度 0.80~0.95。
///   原本的构图在这么重的模糊下已经没了，只剩颜色铺满整屏在缓慢游走。
/// - 熔岩（对应 `LavaBackdropView.FIELD`）：在 128px 高的低分辨率画布上用 5 个巨大
///   椭圆（smooth-min 融合）画出连续色带，颜色取自封面（`LavaPalette` 的亮度口径），
///   再两遍 9-tap 模糊、最后抖动输出。
///
/// 两套的动作都只跟真实时间走；音频只做幅度/尺寸的微调，不会重启时间轴。
struct NowPlayingShaderBackdrop: View {
    let artwork: PlatformImage?
    let artworkKey: String?
    let colors: ArtworkColors
    let style: PlayerBackdropStyle
    let running: Bool
    let dark: Bool
    let increasedContrast: Bool
    let reduceMotion: Bool

    var body: some View {
        ShaderBackdropSurface(artwork: artwork, artworkKey: artworkKey, colors: colors, style: style,
                              running: running, dark: dark, increasedContrast: increasedContrast,
                              reduceMotion: reduceMotion)
            .allowsHitTesting(false)
            .accessibilityHidden(true)
            .ignoresSafeArea()
    }
}

private struct ShaderBackdropSurface: PlatformViewRepresentable {
    let artwork: PlatformImage?
    let artworkKey: String?
    let colors: ArtworkColors
    let style: PlayerBackdropStyle
    let running: Bool
    let dark: Bool
    let increasedContrast: Bool
    let reduceMotion: Bool

    #if os(macOS)
    func makeNSView(context: Context) -> ShaderBackdropNativeView { makeView() }
    func updateNSView(_ view: ShaderBackdropNativeView, context: Context) { update(view) }
    #else
    func makeUIView(context: Context) -> ShaderBackdropNativeView { makeView() }
    func updateUIView(_ view: ShaderBackdropNativeView, context: Context) { update(view) }
    #endif

    private func makeView() -> ShaderBackdropNativeView {
        let view = ShaderBackdropNativeView(frame: .zero)
        update(view)
        return view
    }

    private func update(_ view: ShaderBackdropNativeView) {
        view.update(artwork: artwork, artworkKey: artworkKey, colors: colors, style: style,
                    running: running, dark: dark, increasedContrast: increasedContrast,
                    reduceMotion: reduceMotion)
    }
}

/// 四个通道：熔岩场 → 横向模糊 → 纵向模糊 → 输出；流体只走一个通道。
final class ShaderBackdropRenderer: @unchecked Sendable {
    private static let preparation = Task.detached(priority: .userInitiated) { ShaderBackdropRenderer() }
    static func prepared() async -> ShaderBackdropRenderer { await preparation.value }

    let preparedOnMainThread: Bool
    let device: MTLDevice?
    let queue: MTLCommandQueue?
    private let fluidPipeline: MTLRenderPipelineState?
    private let lavaFieldPipeline: MTLRenderPipelineState?
    private let blurPipeline: MTLRenderPipelineState?
    private let outputPipeline: MTLRenderPipelineState?
    private let slots = DispatchSemaphore(value: 3)
    private var fieldA: MTLTexture?
    private var fieldB: MTLTexture?
    private var fieldSize = (0, 0)
    private static let logger = Logger(subsystem: "wow.caicai.coda", category: "BackdropStyle")

    /// 熔岩场高度：veil 用 128，模糊后已经足够柔。
    static let fieldHeight = 128

    /// 与 MSL 里的 `Uniforms` 一一对应；两边都把 SIMD4 字段对齐到 16 字节。
    struct Uniforms {
        var size: SIMD2<Float>
        var time: Float
        var darkness: Float
        var contrast: Float
        var blend: Float
        var energy: Float
        var pulse: Float
        var tintA: SIMD4<Float>
        var tintB: SIMD4<Float>
        var bandsLow: SIMD4<Float>
        var bandsHigh: SIMD4<Float>
        var melodyPulse: Float
        var melody: Float
        var detail: Float

        init(size: SIMD2<Float>, time: Float, darkness: Float, contrast: Float, blend: Float,
             energy: Float = 0, pulse: Float = 0,
             tintA: SIMD4<Float> = SIMD4<Float>(0.16, 0.16, 0.20, 1),
             tintB: SIMD4<Float> = SIMD4<Float>(0.09, 0.09, 0.12, 1),
             bands: [Float] = [], melodyPulse: Float = 0, melody: Float = 0, detail: Float = 0) {
            self.size = size
            self.time = time
            self.darkness = darkness
            self.contrast = contrast
            self.blend = blend
            self.energy = energy
            self.pulse = pulse
            self.tintA = tintA
            self.tintB = tintB
            self.melodyPulse = melodyPulse
            self.melody = melody
            self.detail = detail
            func band(_ i: Int) -> Float { i < bands.count ? bands[i] : 0 }
            bandsLow = SIMD4<Float>(band(0), band(1), band(2), band(3))
            bandsHigh = SIMD4<Float>(band(4), band(5), 0, 0)
        }
    }

    private init() {
        preparedOnMainThread = Thread.isMainThread
        let device = MTLCreateSystemDefaultDevice()
        self.device = device
        queue = device?.makeCommandQueue()

        func makePipeline(_ library: MTLLibrary?, _ fragment: String,
                          _ format: MTLPixelFormat) -> MTLRenderPipelineState? {
            guard let device, let library,
                  let vertexFunction = library.makeFunction(name: "backdropStyleVertex"),
                  let fragmentFunction = library.makeFunction(name: fragment) else { return nil }
            let descriptor = MTLRenderPipelineDescriptor()
            descriptor.vertexFunction = vertexFunction
            descriptor.fragmentFunction = fragmentFunction
            descriptor.colorAttachments[0].pixelFormat = format
            do {
                return try device.makeRenderPipelineState(descriptor: descriptor)
            } catch {
                Self.logger.error("Backdrop style pipeline failed: \(error.localizedDescription, privacy: .public)")
                return nil
            }
        }

        let library = try? device?.makeLibrary(source: Self.shader, options: nil)
        fluidPipeline = makePipeline(library, "fluidFragment", .bgra8Unorm)
        lavaFieldPipeline = makePipeline(library, "lavaFieldFragment", .rgba16Float)
        blurPipeline = makePipeline(library, "blurFragment", .rgba16Float)
        outputPipeline = makePipeline(library, "outputFragment", .bgra8Unorm)
    }

    var isAvailable: Bool {
        fluidPipeline != nil && lavaFieldPipeline != nil && blurPipeline != nil
            && outputPipeline != nil && queue != nil
    }

    @discardableResult
    func render(style: PlayerBackdropStyle, drawable: CAMetalDrawable,
                current: MTLTexture?, previous: MTLTexture?,
                uniforms: Uniforms, palette: [SIMD4<Float>]) -> MTLCommandBuffer? {
        guard let queue, slots.wait(timeout: .now()) == .success else { return nil }
        guard let command = queue.makeCommandBuffer() else { slots.signal(); return nil }
        var uniforms = uniforms
        let isLava = style == .lava
        if !isLava {
            guard let pipeline = fluidPipeline, let current else { slots.signal(); return nil }
            encode(command, pipeline: pipeline, color: drawable.texture, uniforms: &uniforms,
                   palette: palette, step: nil, textures: [current, previous ?? current])
        } else {
            guard let fieldPipeline = lavaFieldPipeline, let blur = blurPipeline,
                  let output = outputPipeline, let device else { slots.signal(); return nil }
            let aspect = max(uniforms.size.x, 1) / max(uniforms.size.y, 1)
            let height = Self.fieldHeight
            let width = min(512, max(64, Int((Float(height) * aspect).rounded())))
            if fieldSize != (width, height) || fieldA == nil {
                let descriptor = MTLTextureDescriptor.texture2DDescriptor(
                    pixelFormat: .rgba16Float, width: width, height: height, mipmapped: false)
                descriptor.usage = [.renderTarget, .shaderRead]
                descriptor.storageMode = .private
                fieldA = device.makeTexture(descriptor: descriptor)
                fieldB = device.makeTexture(descriptor: descriptor)
                fieldSize = (width, height)
            }
            guard let a = fieldA, let b = fieldB else { slots.signal(); return nil }
            encode(command, pipeline: fieldPipeline, color: a, uniforms: &uniforms,
                   palette: palette, step: nil, textures: [])
            // veil 的模糊步长按高度归一化，横向要除纵横比。
            encode(command, pipeline: blur, color: b, uniforms: &uniforms, palette: nil,
                   step: SIMD4<Float>(0.02475 / aspect, 0, 0, 0), textures: [a])
            encode(command, pipeline: blur, color: a, uniforms: &uniforms, palette: nil,
                   step: SIMD4<Float>(0, 0.02475, 0, 0), textures: [b])
            encode(command, pipeline: output, color: drawable.texture, uniforms: &uniforms,
                   palette: nil, step: nil, textures: [a])
        }
        command.present(drawable)
        let semaphore = slots
        command.addCompletedHandler { _ in semaphore.signal() }
        command.commit()
        return command
    }

    private func encode(_ command: MTLCommandBuffer, pipeline: MTLRenderPipelineState,
                        color: MTLTexture, uniforms: inout Uniforms,
                        palette: [SIMD4<Float>]?, step: SIMD4<Float>?, textures: [MTLTexture]) {
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = color
        pass.colorAttachments[0].loadAction = .dontCare
        pass.colorAttachments[0].storeAction = .store
        guard let encoder = command.makeRenderCommandEncoder(descriptor: pass) else { return }
        encoder.setRenderPipelineState(pipeline)
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<Uniforms>.stride, index: 0)
        if let palette {
            palette.withUnsafeBytes { raw in
                if let base = raw.baseAddress {
                    encoder.setFragmentBytes(base, length: raw.count, index: 1)
                }
            }
        }
        if let step {
            var value = step
            encoder.setFragmentBytes(&value, length: MemoryLayout<SIMD4<Float>>.stride, index: 2)
        }
        for (index, texture) in textures.enumerated() {
            encoder.setFragmentTexture(texture, index: index)
        }
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        encoder.endEncoding()
    }

    private static let shader = """
    #include <metal_stdlib>
    using namespace metal;

    struct Vertex { float4 position [[position]]; float2 uv; };

    struct Uniforms {
        float2 size;
        float time, darkness, contrast, blend, energy, pulse;
        float4 tintA, tintB;
        float4 bandsLow, bandsHigh;
        float melodyPulse, melody, detail;
    };

    vertex Vertex backdropStyleVertex(uint id [[vertex_id]]) {
        float2 p = float2((id << 1) & 2, id & 2);
        return { float4(p * 2.0 - 1.0, 0.0, 1.0), float2(p.x, 1.0 - p.y) };
    }

    float3 sampleTone(texture2d<float> image, float2 uv) {
        constexpr sampler sampling(coord::normalized, address::clamp_to_edge, filter::linear);
        return image.sample(sampling, uv).rgb;
    }

    // ── 流体：veil.music MacShaders.MESH 的等价实现 ──
    // 采样范围放大到 1.25 倍（(uv-.5)*.8+.5），网格变形只跟时间走，
    // 最后饱和度 ×2、基线亮度 80%，鼓点线性提亮到 95%。
    fragment float4 fluidFragment(Vertex v [[stage_in]], constant Uniforms &u [[buffer(0)]],
                                  texture2d<float> current [[texture(0)]],
                                  texture2d<float> previous [[texture(1)]]) {
        float t = u.time;
        float2 p = (v.uv - 0.5) * 0.8;
        // warpMix：acos(sin(pi t / 1.75)) → 平滑阶跃，纯时间驱动
        float s0 = clamp(sin(3.14159265 * t / 1.75), -1.0, 1.0);
        float w0 = acos(s0) / 3.14159265;
        float warpMix = w0 * w0 * (3.0 - 2.0 * w0);
        p += float2(sin(p.y * 5.0 + t * 0.16), sin(p.x * 3.8 - t * 0.12)) * (0.006 + 0.020 * warpMix);
        // 缓慢旋转，周期 60 秒（对应 veil periods[0]）
        float angle = 6.2831853 * fmod(t, 60.0) / 60.0;
        float sn = sin(angle), cs = cos(angle);
        float2 r = float2(cs * p.x + sn * p.y, -sn * p.x + cs * p.y);
        float2 uv = clamp(r + 0.5, 0.0, 1.0);
        float3 currentTone = sampleTone(current, uv);
        float3 color = currentTone;
        if (u.blend < 0.999) color = mix(sampleTone(previous, uv), currentTone, u.blend);
        float g = dot(color, float3(0.3, 0.59, 0.11));
        color = min(float3(0.9951), float3(g) + (color - g) * 2.0);
        color *= 0.80 + 0.15 * clamp(u.pulse, 0.0, 1.0);
        color = clamp(color, 0.07, 0.97);
        color *= mix(1.0, 0.88, u.darkness);
        float dither = fract(52.9829189 * fract(dot(v.position.xy, float2(0.06711056, 0.00583715)))) - 0.5;
        return float4(clamp(color + dither / 255.0, 0.0, 1.0), 1.0);
    }

    // ── 熔岩：veil.music LavaBackdropView 的 FIELD 通道 ──
    float ellipseMask(float2 p, float2 center, float2 radius) {
        return (length((p - center) / radius) - 1.0) * min(radius.x, radius.y);
    }

    float mergeMask(float a, float b, float k) {
        float h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
        return mix(b, a, h) - k * h * (1.0 - h);
    }

    fragment float4 lavaFieldFragment(Vertex v [[stage_in]], constant Uniforms &u [[buffer(0)]],
                                      constant float4 *palette [[buffer(1)]]) {
        float aspect = u.size.x / max(u.size.y, 1.0);
        float t = u.time * 2.4;
        float2 p = float2(v.uv.x * aspect, 1.0 - v.uv.y);
        float x0 = p.x;
        p.x += 0.06 * sin(p.y * 5.0 + t * 0.16) + 0.03 * sin(p.y * 9.0 - t * 0.11);
        p.y += 0.045 * sin(x0 * 3.8 - t * 0.12);
        float center = aspect * 0.61;
        // 鼓点只做线性缩放呼吸（最大 1.25 倍），不位移、不改色，避免全屏爆闪。
        float s = 1.0 + 0.25 * clamp(u.pulse, 0.0, 1.0);
        float energy0 = u.bandsLow.x;
        float mid = u.bandsLow.y;
        float treble = u.bandsLow.z;
        float g = ellipseMask(p, float2(center + 0.19 * sin(t * 0.17), 0.07 + 0.15 * sin(t * 0.12)),
                              float2(0.165 + 0.06 * energy0, 0.49 + 0.025 * energy0) * s);
        g = mergeMask(g, ellipseMask(p, float2(center + 0.21 * sin(t * 0.13 + 0.8), 0.43 + 0.14 * sin(t * 0.18)),
                                     float2(0.18 + 0.055 * energy0, 0.30) * s), 0.12);
        g = mergeMask(g, ellipseMask(p, float2(center - 0.08 + 0.25 * sin(t * 0.11 + 2.0), 0.91 + 0.20 * cos(t * 0.17)),
                                     float2(0.12 + 0.035 * energy0, 0.15) * s), 0.10);
        float side = ellipseMask(p, float2(-0.13 + 0.18 * sin(t * 0.12 + 0.7), 0.79 + 0.18 * sin(t * 0.10)),
                                 float2(0.34, 0.61) * s);
        side = mergeMask(side, ellipseMask(p, float2(aspect + 0.14 + 0.07 * cos(t * 0.13), 0.24 + 0.12 * cos(t * 0.11)),
                                           float2(0.27, 0.70) * s), 0.08);
        float m = ellipseMask(p, float2(aspect * 0.34 + 0.18 * sin(t * 0.10), 1.07 + 0.18 * cos(t * 0.14)),
                              float2(0.31, 0.45) * s);
        m = mergeMask(m, ellipseMask(p, float2(aspect * 0.85 + 0.16 * sin(t * 0.11 + 2.0), 0.17 + 0.16 * cos(t * 0.15)),
                                     float2(0.16, 0.57) * s), 0.08);
        m = mergeMask(m, ellipseMask(p, float2(aspect * 0.94 + 0.14 * cos(t * 0.09), 1.19 + 0.10 * sin(t * 0.12)),
                                     float2(0.37, 0.43) * s), 0.10);
        float gm = 1.0 - smoothstep(-0.012, 0.018, g);
        float sm = 1.0 - smoothstep(-0.012, 0.018, side);
        float mm = 1.0 - smoothstep(-0.012, 0.018, m);
        float3 ink = palette[0].rgb * (0.96 + 0.045 * sin(p.y * 2.0 + p.x) + 0.012 * mid + 0.006 * treble);
        float3 edgeColor = mix(palette[1].rgb,
                               mix(palette[3].rgb, palette[4].rgb, smoothstep(0.0, aspect, p.x)), 0.24);
        float3 color = mix(ink, edgeColor, sm * 0.9);
        color = mix(color, palette[1].rgb * (0.84 + 0.16 * (1.0 - smoothstep(-0.15, 0.05, g))), gm);
        color = mix(color, palette[2].rgb * (0.84 + 0.16 * (1.0 - smoothstep(-0.18, 0.05, m))),
                    mm * (1.0 - gm * 0.65));
        return float4(color, 1.0);
    }

    // 9-tap 高斯（与 veil BLUR 同权重），步长按高度归一化。
    fragment float4 blurFragment(Vertex v [[stage_in]], constant Uniforms &u [[buffer(0)]],
                                 constant float4 &step [[buffer(2)]],
                                 texture2d<float> image [[texture(0)]]) {
        constexpr sampler sampling(coord::normalized, address::clamp_to_edge, filter::linear);
        float2 st = step.xy;
        float3 color = image.sample(sampling, v.uv).rgb * 0.227027027;
        color += (image.sample(sampling, v.uv + st).rgb + image.sample(sampling, v.uv - st).rgb) * 0.194594595;
        color += (image.sample(sampling, v.uv + st * 2.0).rgb + image.sample(sampling, v.uv - st * 2.0).rgb) * 0.121621622;
        color += (image.sample(sampling, v.uv + st * 3.0).rgb + image.sample(sampling, v.uv - st * 3.0).rgb) * 0.054054054;
        color += (image.sample(sampling, v.uv + st * 4.0).rgb + image.sample(sampling, v.uv - st * 4.0).rgb) * 0.016216216;
        return float4(color, 1.0);
    }

    fragment float4 outputFragment(Vertex v [[stage_in]], constant Uniforms &u [[buffer(0)]],
                                   texture2d<float> image [[texture(0)]]) {
        constexpr sampler sampling(coord::normalized, address::clamp_to_edge, filter::linear);
        float3 color = image.sample(sampling, v.uv).rgb;
        color *= mix(1.0, 0.88, u.darkness);
        color *= 1.0 - u.contrast * 0.06;
        float dither = fract(52.9829189 * fract(dot(v.position.xy, float2(0.06711056, 0.00583715)))) - 0.5;
        return float4(clamp(color + dither / 255.0, 0.0, 1.0), 1.0);
    }
    """
}

/// 封面只用来取色和铺底：先缩到 320px，再按 veil 的比例（短边约 6.4%）重模糊。
enum ShaderBackdropPreparation {
    private static let context = CIContext(options: [
        .cacheIntermediates: false, .workingFormat: CIFormat.RGBAh.rawValue
    ])

    static func texture(_ image: CGImage, device: MTLDevice) -> MTLTexture? {
        let limit = 320.0
        let source = CIImage(cgImage: image)
        let scale = min(1.0, limit / Double(max(image.width, image.height)))
        let width = max(1, Int(Double(image.width) * scale))
        let height = max(1, Int(Double(image.height) * scale))
        let resized = source.transformed(by: CGAffineTransform(scaleX: CGFloat(scale), y: CGFloat(scale)))
        // veil: sigma = hypot(w, h) * 0.0454，短边视角大约 6.4%
        let sigma = 0.064 * Double(min(width, height))
        let scaled = resized
            .applyingFilter("CIGaussianBlur", parameters: [kCIInputRadiusKey: sigma])
            .cropped(to: CGRect(x: 0, y: 0, width: width, height: height))
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float,
            width: width, height: height, mipmapped: false)
        descriptor.usage = [.shaderRead]
        descriptor.storageMode = .shared
        guard let texture = device.makeTexture(descriptor: descriptor) else { return nil }
        let rowBytes = width * 8
        var pixels = [UInt16](repeating: 0, count: width * height * 4)
        pixels.withUnsafeMutableBytes { bytes in
            guard let address = bytes.baseAddress else { return }
            context.render(scaled, toBitmap: address, rowBytes: rowBytes,
                bounds: CGRect(x: 0, y: 0, width: width, height: height), format: .RGBAh,
                colorSpace: CGColorSpace(name: CGColorSpace.sRGB))
            texture.replace(region: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0,
                withBytes: address, bytesPerRow: rowBytes)
        }
        return texture
    }

    /// 取 8×8 个采样点得到 5 块颜色，再按 veil `LavaPalette` 的口径压亮度：
    /// 最暗色封顶 0.12~0.21，其余 0.24~0.49，保证字后面有暗底。
    static func palette(_ image: CGImage) -> [SIMD4<Float>] {
        let side = 8
        var pixels = [UInt8](repeating: 0, count: side * side * 4)
        guard let space = CGColorSpace(name: CGColorSpace.sRGB),
              let bitmap = CGContext(data: &pixels, width: side, height: side, bitsPerComponent: 8,
                                     bytesPerRow: side * 4, space: space,
                                     bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else {
            return defaultPalette
        }
        bitmap.interpolationQuality = .medium
        bitmap.draw(image, in: CGRect(x: 0, y: 0, width: side, height: side))
        var colors: [SIMD3<Float>] = []
        colors.reserveCapacity(side * side)
        for index in 0..<(side * side) {
            let offset = index * 4
            colors.append(SIMD3<Float>(Float(pixels[offset]) / 255, Float(pixels[offset + 1]) / 255,
                                       Float(pixels[offset + 2]) / 255))
        }
        let primary = colors.reduce(SIMD3<Float>(repeating: 0), +) / Float(colors.count)
        func chroma(_ color: SIMD3<Float>) -> Float {
            max(color.x, max(color.y, color.z)) - min(color.x, min(color.y, color.z))
        }
        func distance(_ a: SIMD3<Float>, _ b: SIMD3<Float>) -> Float {
            let d = a - b
            return sqrt(d.x * d.x + d.y * d.y + d.z * d.z)
        }
        func luma(_ color: SIMD3<Float>) -> Float {
            color.x * 0.2126 + color.y * 0.7152 + color.z * 0.0722
        }
        func extreme(_ pick: (SIMD3<Float>, SIMD3<Float>) -> Bool) -> SIMD3<Float> {
            colors.reduce(colors[0]) { pick($1, $0) ? $1 : $0 }
        }
        let secondary = extreme {
            distance(primary, $0) * (chroma($0) + 0.12) > distance(primary, $1) * (chroma($1) + 0.12)
        }
        let darkest = colors.reduce(colors[0]) { luma($1) < luma($0) ? $1 : $0 }
        let third = colors[side * 2 + 1]
        let fourth = colors[side * 5 + 6]
        let ordered = [darkest, primary, secondary, third, fourth]
        return ordered.enumerated().map { index, color in
            let high = max(color.x, max(color.y, max(color.z, 0.001)))
            let target = index == 0 ? min(max(high, 0.12), 0.21) : min(max(high, 0.24), 0.49)
            let scale = target / high
            return SIMD4<Float>(min(color.x * scale, 1), min(color.y * scale, 1),
                                min(color.z * scale, 1), 1)
        }
    }

    static let defaultPalette: [SIMD4<Float>] = [
        SIMD4<Float>(0.14, 0.13, 0.16, 1), SIMD4<Float>(0.30, 0.28, 0.34, 1),
        SIMD4<Float>(0.36, 0.26, 0.30, 1), SIMD4<Float>(0.24, 0.28, 0.34, 1),
        SIMD4<Float>(0.32, 0.30, 0.26, 1)
    ]
}

/// 关掉播放页再打开同一首，直接复用上次的模糊纹理与调色盘。
actor ShaderBackdropTextureCache {
    static let shared = ShaderBackdropTextureCache()
    private var tasks: [String: Task<(MTLTexture, [SIMD4<Float>])?, Never>] = [:]
    private var order: [String] = []

    func prepare(_ image: CGImage, key: String?, renderer: ShaderBackdropRenderer)
        async -> (texture: MTLTexture, palette: [SIMD4<Float>])? {
        let key = key.map { "\($0):\(image.width)x\(image.height)" }
        if let key, let task = tasks[key] { return await task.value }
        guard let device = renderer.device else { return nil }
        let task = Task.detached(priority: .userInitiated) { () -> (MTLTexture, [SIMD4<Float>])? in
            guard let texture = ShaderBackdropPreparation.texture(image, device: device) else { return nil }
            return (texture, ShaderBackdropPreparation.palette(image))
        }
        if let key {
            tasks[key] = task
            order.append(key)
            while order.count > 4 { tasks.removeValue(forKey: order.removeFirst()) }
        }
        let result = await task.value
        if result == nil, let key {
            tasks.removeValue(forKey: key)
            order.removeAll { $0 == key }
        }
        return result
    }
}

/// 不在主线程上拿 drawable，也不排队过期帧。
final class ShaderBackdropFrameProducer: @unchecked Sendable {
    struct Frame: @unchecked Sendable {
        let surface: CAMetalLayer
        let renderer: ShaderBackdropRenderer
        let style: PlayerBackdropStyle
        let current: MTLTexture
        let previous: MTLTexture?
        let uniforms: ShaderBackdropRenderer.Uniforms
        let palette: [SIMD4<Float>]

        func draw() {
            guard let drawable = surface.nextDrawable() else { return }
            renderer.render(style: style, drawable: drawable, current: current, previous: previous,
                            uniforms: uniforms, palette: palette)
        }
    }

    private let queue = DispatchQueue(label: "wow.caicai.coda.backdrop-style", qos: .userInitiated,
                                      autoreleaseFrequency: .workItem)
    private let available = DispatchSemaphore(value: 1)

    @discardableResult
    func submit(_ frame: @escaping @Sendable () -> Void) -> Bool {
        guard available.wait(timeout: .now()) == .success else { return false }
        queue.async { [self] in
            defer { available.signal() }
            frame()
        }
        return true
    }
}

private func srgbComponents(_ color: Color) -> SIMD3<Float> {
    let platform = PlatformColor(color)
    #if os(macOS)
    let srgb = platform.usingColorSpace(.sRGB) ?? platform
    return SIMD3<Float>(Float(srgb.redComponent), Float(srgb.greenComponent), Float(srgb.blueComponent))
    #else
    var red: CGFloat = 0, green: CGFloat = 0, blue: CGFloat = 0, alpha: CGFloat = 0
    guard platform.getRed(&red, green: &green, blue: &blue, alpha: &alpha) else {
        return SIMD3<Float>(0.16, 0.16, 0.20)
    }
    return SIMD3<Float>(Float(red), Float(green), Float(blue))
    #endif
}

@MainActor
private final class ShaderBackdropLinkTarget: NSObject {
    weak var view: ShaderBackdropNativeView?
    @objc func step(_ link: CADisplayLink) { view?.step(link) }
}

@MainActor
final class ShaderBackdropNativeView: PlatformView {
    private var renderer: ShaderBackdropRenderer?
    private var surface: CAMetalLayer?
    private let producer = ShaderBackdropFrameProducer()
    private let fallback = CAGradientLayer()
    private let target = ShaderBackdropLinkTarget()
    private var initialization: Task<Void, Never>?
    private var pendingArtwork: (image: CGImage, id: ObjectIdentifier, key: String?)?
    private var link: CADisplayLink?
    private var lastTime: CFTimeInterval?
    private var running = false
    private var needsFrame = false
    private var reducedMotion = false
    private var style: PlayerBackdropStyle = .fluid
    private var motion = FluidBackgroundMotion()
    private var bandScratch = [Double](repeating: 0, count: FluidBackgroundMotion.bandCount)
    private var artworkID: ObjectIdentifier?
    private var preparation: Task<Void, Never>?
    private var current: MTLTexture?
    private var previous: MTLTexture?
    private var transitionStart: CFTimeInterval?
    private var paletteFrom = ShaderBackdropPreparation.defaultPalette
    private var paletteTo = ShaderBackdropPreparation.defaultPalette
    private var dark: Float = 0
    private var targetDark: Float = 0
    private var increasedContrast = false

    override init(frame: CGRect) {
        super.init(frame: frame)
        #if os(macOS)
        wantsLayer = true
        layer?.addSublayer(fallback)
        #else
        backgroundColor = .black
        isUserInteractionEnabled = false
        layer.addSublayer(fallback)
        NotificationCenter.default.addObserver(self, selector: #selector(suspendRendering),
            name: UIApplication.didEnterBackgroundNotification, object: nil)
        NotificationCenter.default.addObserver(self, selector: #selector(resumeRendering),
            name: UIApplication.didBecomeActiveNotification, object: nil)
        #endif
        target.view = self
        initialization = Task { [weak self] in
            let renderer = await ShaderBackdropRenderer.prepared()
            guard !Task.isCancelled, let self, renderer.isAvailable else { return }
            self.renderer = renderer
            let surface = CAMetalLayer()
            surface.device = renderer.device
            surface.pixelFormat = .bgra8Unorm
            surface.framebufferOnly = true
            surface.isOpaque = true
            surface.isHidden = true
            surface.presentsWithTransaction = false
            #if os(macOS)
            self.layer?.addSublayer(surface)
            #else
            self.layer.addSublayer(surface)
            #endif
            self.surface = surface
            self.layoutSurface()
            if let pending = self.pendingArtwork {
                self.pendingArtwork = nil
                self.prepare(pending.image, id: pending.id, key: pending.key)
            }
        }
    }

    required init?(coder: NSCoder) { fatalError("init(coder:) is not used") }

    deinit {
        NotificationCenter.default.removeObserver(self)
        link?.invalidate()
        initialization?.cancel()
        preparation?.cancel()
    }

    #if os(iOS)
    @objc private func suspendRendering() {
        link?.invalidate()
        link = nil
        lastTime = nil
    }

    @objc private func resumeRendering() {
        lastTime = nil
        updateLink()
        drawFrame()
    }
    #endif

    func update(artwork: PlatformImage?, artworkKey: String? = nil, colors: ArtworkColors,
                style: PlayerBackdropStyle, running: Bool, dark: Bool,
                increasedContrast: Bool, reduceMotion: Bool) {
        let redraw = self.style != style || self.running != running
            || self.increasedContrast != increasedContrast || self.reducedMotion != reduceMotion
            || (reduceMotion && targetDark != (dark ? 1 : 0))
        self.style = style
        self.running = running
        self.reducedMotion = reduceMotion
        self.increasedContrast = increasedContrast
        targetDark = dark ? 1 : 0
        if reduceMotion || window == nil { self.dark = targetDark }
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        fallback.colors = [PlatformColor(colors.primary).cgColor, PlatformColor(colors.secondary).cgColor]
        fallback.startPoint = .zero
        fallback.endPoint = CGPoint(x: 1, y: 1)
        fallback.opacity = dark ? 0.73 : 0.98
        CATransaction.commit()
        if let artwork {
            let id = ObjectIdentifier(artwork)
            if id != artworkID, let image = artwork.cgImageRef {
                artworkID = id
                if renderer != nil { prepare(image, id: id, key: artworkKey) }
                else { pendingArtwork = (image, id, artworkKey) }
            }
        }
        if reduceMotion { motion.silence(); previous = nil; transitionStart = nil }
        updateLink()
        if redraw { drawFrame() }
    }

    private func prepare(_ image: CGImage, id: ObjectIdentifier, key: String?) {
        preparation?.cancel()
        guard let renderer else { return }
        preparation = Task { [weak self] in
            guard let result = await ShaderBackdropTextureCache.shared.prepare(image, key: key, renderer: renderer) else { return }
            guard !Task.isCancelled, let self, self.artworkID == id else { return }
            self.paletteFrom = self.currentPalette()
            self.paletteTo = result.palette
            self.previous = self.reducedMotion ? nil : self.current
            self.current = result.texture
            self.transitionStart = self.previous == nil ? nil : CACurrentMediaTime()
            self.updateLink()
            self.drawFrame()
        }
    }

    /// 换封面时调色盘也一起淡入（veil 的 `LavaPaletteTransition` 口径）。
    private func currentPalette() -> [SIMD4<Float>] {
        guard let transitionStart else { return paletteTo }
        let raw = min(1, max(0, (CACurrentMediaTime() - transitionStart) / 0.6))
        let eased = raw * raw * (3 - 2 * raw)
        guard eased < 0.999 else { return paletteTo }
        return zip(paletteFrom, paletteTo).map { from, to in
            SIMD4<Float>(from.x + (to.x - from.x) * Float(eased),
                         from.y + (to.y - from.y) * Float(eased),
                         from.z + (to.z - from.z) * Float(eased), 1)
        }
    }

    #if os(macOS)
    override func hitTest(_ point: NSPoint) -> NSView? { nil }
    override func layout() { super.layout(); layoutSurface() }
    override func viewDidMoveToWindow() { super.viewDidMoveToWindow(); updateLink(); drawFrame() }
    #else
    override func point(inside point: CGPoint, with event: UIEvent?) -> Bool { false }
    override func layoutSubviews() { super.layoutSubviews(); layoutSurface() }
    override func didMoveToWindow() { super.didMoveToWindow(); updateLink(); drawFrame() }
    #endif

    private func layoutSurface() {
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        if fallback.frame != bounds { fallback.frame = bounds }
        if surface?.frame != bounds { surface?.frame = bounds }
        CATransaction.commit()
        guard let surface, bounds.width > 0, bounds.height > 0 else { return }
        // 模糊 / 低分辨率场都不需要高分辨率绘制表面。
        let limit: CGFloat = ProcessInfo.processInfo.isLowPowerModeEnabled ? 640 : 960
        let fit = min(1, limit / max(bounds.width, bounds.height))
        let size = CGSize(width: max(1, (bounds.width * fit).rounded()),
                          height: max(1, (bounds.height * fit).rounded()))
        guard surface.drawableSize != size else { return }
        surface.drawableSize = size
        drawFrame()
    }

    /// 只要还在播放就持续走：不用“谱子静止”去关渲染循环。
    private func updateLink() {
        #if os(iOS)
        guard UIApplication.shared.applicationState != .background else {
            suspendRendering()
            return
        }
        #endif
        guard window != nil, surface != nil, current != nil,
              running || needsFrame || previous != nil || abs(dark - targetDark) > 0.001 else {
            link?.invalidate()
            link = nil
            lastTime = nil
            return
        }
        guard link == nil else { return }
        #if os(macOS)
        let display = displayLink(target: target, selector: #selector(ShaderBackdropLinkTarget.step(_:)))
        #else
        let display = CADisplayLink(target: target, selector: #selector(ShaderBackdropLinkTarget.step(_:)))
        display.preferredFramesPerSecond = 60
        #endif
        display.add(to: .main, forMode: .common)
        link = display
    }

    fileprivate func step(_ display: CADisplayLink) {
        let now = CACurrentMediaTime()
        guard let lastTime else { self.lastTime = now; return }
        let delta = min(max(now - lastTime, 0), 0.1)
        self.lastTime = now
        dark += (targetDark - dark) * Float(1 - exp(-delta / 0.25))
        let spectrum = AudioSpectrum.shared
        let live = running && spectrum.tapState == .tapped && spectrum.isLive
        let onsets = spectrum.takeOnsets()
        for i in 0..<FluidBackgroundMotion.bandCount {
            bandScratch[i] = live ? Double(spectrum.backgroundLevel(at: i)) : 0
        }
        motion.advance(delta: delta, levels: bandScratch, bassOnset: live ? Double(onsets.bass) : 0,
                       melodyOnset: live ? Double(onsets.melody) : 0, flowing: running)
        drawFrame()
        updateLink()
    }

    private func drawFrame() {
        #if os(iOS)
        guard UIApplication.shared.applicationState != .background else { return }
        #endif
        guard window != nil, let renderer, let surface, let current,
              bounds.width > 0, bounds.height > 0 else { return }
        let blend = transitionStart.map { min(1, max(0, (CACurrentMediaTime() - $0) / 0.6)) } ?? 1
        let eased = Float(blend * blend * (3 - 2 * blend))
        let uniforms = ShaderBackdropRenderer.Uniforms(
            size: SIMD2<Float>(Float(bounds.width), Float(bounds.height)),
            time: Float(motion.time), darkness: dark, contrast: increasedContrast ? 1 : 0,
            blend: eased, energy: Float(motion.energy), pulse: Float(motion.pulse),
            bands: motion.bands.map { Float($0) }, melodyPulse: Float(motion.melodyPulse),
            melody: Float(motion.melody), detail: Float(motion.detail))
        let priorTexture = previous
        if surface.isHidden {
            CATransaction.begin()
            CATransaction.setDisableActions(true)
            surface.isHidden = false
            CATransaction.commit()
        }
        let frame = ShaderBackdropFrameProducer.Frame(surface: surface, renderer: renderer, style: style,
            current: current, previous: priorTexture, uniforms: uniforms, palette: currentPalette())
        needsFrame = !producer.submit { frame.draw() }
        if needsFrame { updateLink() }
        if blend >= 1 { self.previous = nil; transitionStart = nil }
    }
}
