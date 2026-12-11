import Testing
@testable import CodaCore

@Suite struct BackdropStyleTests {
    /// 旧的 `luminous` 值必须继续有效，否则已选流体的用户会被重置回默认。
    @Test func styleRawValuesAreStable() {
        #expect(PlayerBackdropStyle.artworkFlow.rawValue == "artworkFlow")
        #expect(PlayerBackdropStyle.fluid.rawValue == "luminous")
        #expect(PlayerBackdropStyle.lava.rawValue == "lava")
        #expect(PlayerBackdropStyle.storageKey == "player.backdropStyle")
        #expect(PlayerBackdropStyle.allCases.count == 3)
    }

    /// 着色器按一个 uniform buffer 读取，每个字段都必须落在 MSL 期望的位置上。
    @Test func uniformLayoutMatchesShader() {
        typealias Uniforms = ShaderBackdropRenderer.Uniforms
        #expect(MemoryLayout<Uniforms>.offset(of: \\.time) == 8)
        #expect(MemoryLayout<Uniforms>.offset(of: \\.darkness) == 12)
        #expect(MemoryLayout<Uniforms>.offset(of: \\.contrast) == 16)
        #expect(MemoryLayout<Uniforms>.offset(of: \\.blend) == 20)
        #expect(MemoryLayout<Uniforms>.offset(of: \\.energy) == 24)
        #expect(MemoryLayout<Uniforms>.offset(of: \\.pulse) == 28)
        #expect(MemoryLayout<Uniforms>.offset(of: \\.tintA) == 32)
        #expect(MemoryLayout<Uniforms>.offset(of: \\.tintB) == 48)
        #expect(MemoryLayout<Uniforms>.offset(of: \\.bandsLow) == 64)
        #expect(MemoryLayout<Uniforms>.offset(of: \\.bandsHigh) == 80)
        #expect(MemoryLayout<Uniforms>.offset(of: \\.melodyPulse) == 96)
        #expect(MemoryLayout<Uniforms>.offset(of: \\.melody) == 100)
        #expect(MemoryLayout<Uniforms>.offset(of: \\.detail) == 104)
        #expect(MemoryLayout<Uniforms>.stride == 112)
    }

    /// 时间必须独立于音频推进，否则暂停频谱就会冻住画面。
    @Test func motionClockDoesNotDependOnBands() {
        var motion = FluidBackgroundMotion()
        for _ in 0..<8 { motion.advance(delta: 1.0 / 60.0, levels: [], flowing: true) }
        #expect(motion.time > 0)
        #expect(motion.bands.allSatisfy { $0 == 0 })
        var paused = FluidBackgroundMotion()
        for _ in 0..<8 { paused.advance(delta: 1.0 / 60.0, levels: [1, 1, 1, 1, 1, 1], flowing: false) }
        #expect(paused.time == 0)
    }
}
