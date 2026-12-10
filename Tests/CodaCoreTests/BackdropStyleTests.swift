import Testing
@testable import CodaCore

@Suite struct BackdropStyleTests {
    @Test func styleRawValuesAreStable() {
        #expect(PlayerBackdropStyle.artworkFlow.rawValue == "artworkFlow")
        #expect(PlayerBackdropStyle.luminous.rawValue == "luminous")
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
}
