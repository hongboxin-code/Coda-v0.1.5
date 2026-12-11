import CoreImage
import MetalKit
import QuartzCore
import SwiftUI
import os

/// 流体 / 熔岩 两套播放页背景。
///
/// **不铺封面图，也不铺模糊图**：底色是从封面提取的纯颜色渐变，只有颜色块
/// 在全屏游走。所以画面看不到封面的任何轮廓、文字、构图，只有这张图的颜色
/// 在慢慢流。
///
/// 动画时间只跟真实时间走（暂停时停），**不跟节拍重启**：音频只做幅度上的
/// 微调，没有频谱数据也照常流动，不会出现“等一拍就停一下”。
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

/// 两套着色器各一条管线；每帧只改一组 uniform。
final class ShaderBackdropRenderer: @unchecked Sendable {
    // 首次创建设备 / 库 / 管线可能耗时几百毫秒，编译从不在 UI 线程发生。
    private static let preparation = Task.detached(priority: .userInitiated) { ShaderBackdropRenderer() }
    static func prepared() async -> ShaderBackdropRenderer { await preparation.value }

    let preparedOnMainThread: Bool
    let device: MTLDevice?
    let queue: MTLCommandQueue?
    private let fluidPipeline: MTLRenderPipelineState?
    private let lavaPipeline: MTLRenderPipelineState?
    private let slots = DispatchSemaphore(value: 3)
    private static let logger = Logger(subsystem: "wow.caicai.coda", category: "BackdropStyle")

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

        func makePipeline(_ library: MTLLibrary?, _ fragment: String) -> MTLRenderPipelineState? {
            guard let device, let library,
                  let vertexFunction = library.makeFunction(name: "backdropStyleVertex"),
                  let fragmentFunction = library.makeFunction(name: fragment) else { return nil }
            let descriptor = MTLRenderPipelineDescriptor()
            descriptor.vertexFunction = vertexFunction
            descriptor.fragmentFunction = fragmentFunction
            descriptor.colorAttachments[0].pixelFormat = .bgra8Unorm
            do {
                return try device.makeRenderPipelineState(descriptor: descriptor)
            } catch {
                Self.logger.error("Backdrop style pipeline failed: \(error.localizedDescription, privacy: .public)")
                return nil
            }
        }

        let library = try? device?.makeLibrary(source: Self.shader, options: nil)
        fluidPipeline = makePipeline(library, "fluidFragment")
        lavaPipeline = makePipeline(library, "lavaFragment")
    }

    func pipeline(for style: PlayerBackdropStyle) -> MTLRenderPipelineState? {
        switch style {
        case .fluid: return fluidPipeline
        case .lava: return lavaPipeline
        case .artworkFlow: return fluidPipeline
        }
    }

    var isAvailable: Bool { fluidPipeline != nil && lavaPipeline != nil && queue != nil }

    @discardableResult
    func render(target: MTLTexture, current: MTLTexture?, previous: MTLTexture?,
                uniforms: Uniforms, style: PlayerBackdropStyle,
                drawable: CAMetalDrawable? = nil) -> MTLCommandBuffer? {
        guard let pipeline = pipeline(for: style), let queue,
              slots.wait(timeout: .now()) == .success else { return nil }
        guard let command = queue.makeCommandBuffer() else { slots.signal(); return nil }
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = target
        pass.colorAttachments[0].loadAction = .dontCare
        pass.colorAttachments[0].storeAction = .store
        guard let encoder = command.makeRenderCommandEncoder(descriptor: pass) else {
            slots.signal()
            return nil
        }
        var frameUniforms = uniforms
        encoder.setRenderPipelineState(pipeline)
        encoder.setFragmentBytes(&frameUniforms, length: MemoryLayout<Uniforms>.stride, index: 0)
        if let current { encoder.setFragmentTexture(current, index: 0) }
        if let source = previous ?? current { encoder.setFragmentTexture(source, index: 1) }
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        encoder.endEncoding()
        if let drawable { command.present(drawable) }
        let semaphore = slots
        command.addCompletedHandler { _ in semaphore.signal() }
        command.commit()
        return command
    }

    /// MSL 作为库源码编译：不依赖 iOS 17+ 的 layerEffect，也不需要找 bundle 里的 metallib。
    /// 纹理只当“调色盘”用：只在固定锚点上取样颜色，不铺满屏幕。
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

    float lum(float3 color) {
        return dot(color, float3(0.299, 0.587, 0.114));
    }

    // 把取到的颜色亮度拉到中等，避免某块颜色太暗或太亮吃掉其它颜色。
    float3 boostTone(float3 c) {
        float l = max(lum(c), 0.03);
        c *= clamp(0.58 / l, 0.45, 3.2);
        return clamp(c, 0.0, 1.0);
    }

    // 封面只做“取色盘”：在固定锚点取色，完全不呈现原图结构。
    float3 paletteTone(texture2d<float> image, float2 anchor) {
        constexpr sampler sampling(coord::normalized, address::clamp_to_edge, filter::linear);
        return boostTone(image.sample(sampling, clamp(anchor, float2(0.02), float2(0.98))).rgb);
    }

    // 五个游走色块：颜色来自封面五个固定点位，位置按自己的固定转速绕圈。
    constant float2 washAnchor[5] = {
        float2(0.22, 0.28), float2(0.78, 0.22), float2(0.52, 0.56),
        float2(0.16, 0.78), float2(0.84, 0.74)
    };
    // 每个色块自己的转速倍率，彼此不同步，就不会整屏一起“呼吸”。
    constant float2 washSpeed[5] = {
        float2(0.83, 0.61), float2(0.57, 0.97), float2(0.71, 0.44),
        float2(0.49, 0.79), float2(0.91, 0.53)
    };
    constant float washPhase[5] = { 0.0, 1.27, 2.61, 3.94, 5.18 };

    // 色块层：位置完全由时间驱动，没有节拍也会一直走；返回加权平均色和覆盖度。
    float3 washLayer(texture2d<float> image, float2 uv, constant Uniforms &u,
                     float spread, float softness, thread float &weight) {
        float t = u.time;
        float2 aspect = u.size / min(u.size.x, u.size.y);
        float3 total = float3(0.0);
        weight = 0.0;
        for (uint i = 0; i < 5; ++i) {
            float phase = washPhase[i];
            float2 center = washAnchor[i] + float2(
                sin(t * 0.055 * washSpeed[i].x + phase),
                cos(t * 0.048 * washSpeed[i].y + phase * 1.7)) * spread;
            float3 tone = paletteTone(image, washAnchor[i]);
            float2 delta = (uv - center) * aspect;
            float falloff = exp(-dot(delta, delta) / softness);
            total += tone * falloff;
            weight += falloff;
        }
        return total / max(weight, 0.001);
    }

    // 纯颜色底色：三块取色做柔和渐变，画面里没有任何图片轮廓。
    float3 colorBase(texture2d<float> image, float2 uv, float gain) {
        float3 top = paletteTone(image, float2(0.30, 0.16));
        float3 bottom = paletteTone(image, float2(0.74, 0.84));
        float3 side = paletteTone(image, float2(0.14, 0.58));
        float3 gradient = mix(top, bottom, smoothstep(0.0, 1.0, uv.y));
        gradient = mix(gradient, side, 0.35 * (1.0 - smoothstep(0.0, 0.80, uv.y)));
        return gradient * gain;
    }

    // 流体：封面取色铺的底色 + 五块封面取色在全屏缓慢游走。
    float3 fluidComposition(texture2d<float> image, float2 uv, constant Uniforms &u) {
        float t = u.time;
        float3 base = colorBase(image, uv, 0.46);
        float weight = 0.0;
        float3 wash = washLayer(image, uv, u, 0.46, 0.16, weight);
        float cover = clamp(weight * 1.35, 0.0, 1.0);
        // 呼吸只跟时间走，音频只是加法，所以安静段落也不会冻住。
        float amount = clamp(0.30 + 0.10 * sin(t * 0.23) + 0.06 * u.energy, 0.0, 0.70) * cover;
        float3 color = mix(base, wash, amount);
        color += wash * cover * 0.16;
        return color;
    }

    // 熔岩：同样只有颜色。底色压到近黑的深色，取色块当成发光岩浆在全屏流。
    float3 lavaComposition(texture2d<float> image, float2 uv, constant Uniforms &u) {
        float t = u.time;
        float3 base = colorBase(image, uv, 0.13);
        base = mix(base, float3(0.018, 0.016, 0.022), 0.42);
        float weight = 0.0;
        float3 wash = washLayer(image, uv, u, 0.50, 0.075, weight);
        float body = smoothstep(0.28, 1.20, weight);
        float glow = 0.85 + 0.06 * sin(t * 0.19) + 0.05 * u.energy;
        float3 color = base + wash * (0.42 + 1.05 * body) * glow;
        color += wash * pow(body, 2.2) * 0.32;
        return color;
    }

    // 统一的收尾：饱和度、随外观的明暗、白字可读性上限、底部渐隐和抖动。
    float3 gradeBackdrop(float3 color, float2 uv, float2 pixel, constant Uniforms &u,
                         float saturation, float ceilingLight, float ceilingDark,
                         float bottomLight, float bottomDark) {
        float luminance = dot(color, float3(0.299, 0.587, 0.114));
        color = clamp(luminance + (color - luminance) * saturation, 0.0, 1.0);
        color *= mix(0.96, 0.72, u.darkness);
        float peak = max(color.r, max(color.g, color.b));
        float brightness = dot(color, float3(0.299, 0.587, 0.114));
        float colorAllowance = 0.6 * (1.0 - u.darkness) * (1.0 - u.contrast);
        float highlight = mix(peak, brightness, colorAllowance);
        float ceiling = mix(ceilingLight, ceilingDark, u.darkness) - u.contrast * 0.08;
        color *= min(1.0, ceiling / max(highlight, 0.001));
        float bottomShade = mix(bottomLight, bottomDark, u.darkness) * smoothstep(0.45, 1.0, uv.y);
        float edgeShade = smoothstep(0.30, 0.78, length(uv - 0.5)) * (0.10 * u.darkness);
        color *= 1.0 - bottomShade - edgeShade - u.contrast * 0.08;
        float noise = fract(52.9829189 * fract(dot(pixel, float2(0.06711056, 0.00583715)))) - 0.5;
        return clamp(max(color, 0.015) + noise / 255.0, 0.0, 1.0);
    }

    fragment float4 fluidFragment(Vertex v [[stage_in]], constant Uniforms &u [[buffer(0)]],
                                  texture2d<float> current [[texture(0)]],
                                  texture2d<float> previous [[texture(1)]]) {
        float3 color;
        if (u.blend >= 0.999) color = fluidComposition(current, v.uv, u);
        else if (u.blend <= 0.001) color = fluidComposition(previous, v.uv, u);
        else color = mix(fluidComposition(previous, v.uv, u),
                         fluidComposition(current, v.uv, u), u.blend);
        return float4(gradeBackdrop(color, v.uv, v.position.xy, u, 1.45, 0.84, 0.66, 0.05, 0.16), 1.0);
    }

    fragment float4 lavaFragment(Vertex v [[stage_in]], constant Uniforms &u [[buffer(0)]],
                                 texture2d<float> current [[texture(0)]],
                                 texture2d<float> previous [[texture(1)]]) {
        float3 color;
        if (u.blend >= 0.999) color = lavaComposition(current, v.uv, u);
        else if (u.blend <= 0.001) color = lavaComposition(previous, v.uv, u);
        else color = mix(lavaComposition(previous, v.uv, u), lavaComposition(current, v.uv, u), u.blend);
        return float4(gradeBackdrop(color, v.uv, v.position.xy, u, 1.5, 0.78, 0.58, 0.12, 0.34), 1.0);
    }
    """
}

/// 封面只用来取色，所以可以模糊得更狠：颜色更稳，也不会留下任何轮廓。
enum ShaderBackdropPreparation {
    private static let context = CIContext(options: [
        .cacheIntermediates: false, .workingFormat: CIFormat.RGBAh.rawValue
    ])

    static func texture(_ image: CGImage, device: MTLDevice) -> MTLTexture? {
        guard let softened = ArtworkFlowPreparation.soften(image) else { return nil }
        let source = CIImage(cgImage: softened)
        let width = max(1, Int(ceil(source.extent.width)))
        let height = max(1, Int(ceil(source.extent.height)))
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float,
            width: width, height: height, mipmapped: false)
        descriptor.usage = [.shaderRead]
        descriptor.storageMode = .shared
        guard let texture = device.makeTexture(descriptor: descriptor) else { return nil }
        let rowBytes = width * 8
        var pixels = [UInt16](repeating: 0, count: width * height * 4)
        pixels.withUnsafeMutableBytes { bytes in
            guard let address = bytes.baseAddress else { return }
            context.render(source, toBitmap: address, rowBytes: rowBytes,
                bounds: CGRect(x: 0, y: 0, width: width, height: height), format: .RGBAh,
                colorSpace: CGColorSpace(name: CGColorSpace.sRGB))
            texture.replace(region: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0,
                withBytes: address, bytesPerRow: rowBytes)
        }
        return texture
    }
}

/// 关掉播放页再打开同一首，直接复用上次的取色纹理。
actor ShaderBackdropTextureCache {
    static let shared = ShaderBackdropTextureCache()
    private var tasks: [String: Task<MTLTexture?, Never>] = [:]
    private var order: [String] = []

    func texture(for image: CGImage, key: String?, renderer: ShaderBackdropRenderer) async -> MTLTexture? {
        let key = key.map { "\($0):\(image.width)x\(image.height)" }
        if let key, let task = tasks[key] { return await task.value }
        guard let device = renderer.device else { return nil }
        let task = Task.detached(priority: .userInitiated) {
            ShaderBackdropPreparation.texture(image, device: device)
        }
        if let key {
            tasks[key] = task
            order.append(key)
            while order.count > 4 { tasks.removeValue(forKey: order.removeFirst()) }
        }
        let texture = await task.value
        if texture == nil, let key {
            tasks.removeValue(forKey: key)
            order.removeAll { $0 == key }
        }
        return texture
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

        func draw() {
            guard let drawable = surface.nextDrawable() else { return }
            renderer.render(target: drawable.texture, current: current, previous: previous,
                            uniforms: uniforms, style: style, drawable: drawable)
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
    private var dark: Float = 0
    private var targetDark: Float = 0
    private var increasedContrast = false
    private var tintA = SIMD3<Float>(0.16, 0.16, 0.20)
    private var tintB = SIMD3<Float>(0.09, 0.09, 0.12)
    private var targetTintA = SIMD3<Float>(0.16, 0.16, 0.20)
    private var targetTintB = SIMD3<Float>(0.09, 0.09, 0.12)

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
        targetTintA = srgbComponents(colors.primary)
        targetTintB = srgbComponents(colors.secondary)
        if reduceMotion || window == nil {
            self.dark = targetDark
            tintA = targetTintA
            tintB = targetTintB
        }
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
            let texture = await ShaderBackdropTextureCache.shared.texture(for: image, key: key, renderer: renderer)
            guard !Task.isCancelled, let self, self.artworkID == id, let texture else { return }
            self.previous = self.reducedMotion ? nil : self.current
            self.current = texture
            self.transitionStart = self.previous == nil ? nil : CACurrentMediaTime()
            self.updateLink()
            self.drawFrame()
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
        let limit: CGFloat = ProcessInfo.processInfo.isLowPowerModeEnabled ? 640 : 960
        let fit = min(1, limit / max(bounds.width, bounds.height))
        let size = CGSize(width: max(1, (bounds.width * fit).rounded()),
                          height: max(1, (bounds.height * fit).rounded()))
        guard surface.drawableSize != size else { return }
        surface.drawableSize = size
        drawFrame()
    }

    /// 只要还在播放就持续走：不再用“谱子静止”去关掉渲染循环，
    /// 否则安静段落会直接冻屏，下一个鼓点又跳起来。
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
        // 不再做 30Hz 闸门：每帧都推进时间，画面不会一跳一跳。
        let delta = min(max(now - lastTime, 0), 0.1)
        self.lastTime = now
        dark += (targetDark - dark) * Float(1 - exp(-delta / 0.25))
        tintA += (targetTintA - tintA) * Float(1 - exp(-delta / 0.35))
        tintB += (targetTintB - tintB) * Float(1 - exp(-delta / 0.35))
        let spectrum = AudioSpectrum.shared
        let live = running && spectrum.tapState == .tapped && spectrum.isLive
        let onsets = spectrum.takeOnsets()
        for i in 0..<FluidBackgroundMotion.bandCount {
            bandScratch[i] = live ? Double(spectrum.backgroundLevel(at: i)) : 0
        }
        // 时间轴只看真实时间；频谱只调幅度。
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
            tintA: SIMD4<Float>(tintA, 1), tintB: SIMD4<Float>(tintB, 1),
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
            current: current, previous: priorTexture, uniforms: uniforms)
        needsFrame = !producer.submit { frame.draw() }
        if needsFrame { updateLink() }
        if blend >= 1 { self.previous = nil; transitionStart = nil }
    }
}
