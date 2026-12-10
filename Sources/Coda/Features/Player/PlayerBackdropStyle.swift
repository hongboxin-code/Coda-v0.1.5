import SwiftUI

/// 播放页动态背景的风格。
///
/// 流体沿用原有的 ArtworkFlow 渲染链路；流光与熔岩走 `NowPlayingShaderBackdrop`
/// 里独立的 Metal 渲染器。三者共用同一份封面纹理准备链路和同一套六段频谱 /
/// 节拍模型，切换只影响着色器，不打断正在播放的音频。
enum PlayerBackdropStyle: String, CaseIterable, Identifiable {
    /// 封面吸色的流体（原有 ArtworkFlow 实现）。
    case artworkFlow
    /// 流光：Kawase 模糊 + 域扭曲，光带在封面颜色里缓慢流动。
    case luminous
    /// 熔岩：封面取色的熔岩色块，低频鼓点把色块半径顶到 1.25 倍。
    case lava

    /// 设置页与播放页共用的 UserDefaults 键。
    static let storageKey = "player.backdropStyle"

    var id: String { rawValue }

    var displayName: String {
        switch self {
        case .artworkFlow: return String(localized: "流体")
        case .luminous: return String(localized: "流光")
        case .lava: return String(localized: "熔岩")
        }
    }

    var detail: String {
        switch self {
        case .artworkFlow:
            return String(localized: "封面取色的柔和流体，低频鼓点让色块轻轻呼吸")
        case .luminous:
            return String(localized: "封面化作流动的光带，鼓点只带来一次短促提亮")
        case .lava:
            return String(localized: "封面取色的熔岩色块缓慢翻滚，边缘发光，鼓点把色块顶大")
        }
    }
}

/// 设置页里的「播放页背景」区块。
struct PlayerBackdropSection: View {
    @AppStorage(PlayerBackdropStyle.storageKey) private var style = PlayerBackdropStyle.artworkFlow

    var body: some View {
        Section {
            Picker("背景风格", selection: $style) {
                ForEach(PlayerBackdropStyle.allCases) { option in
                    Text(option.displayName).tag(option)
                }
            }
            Text(style.detail)
                .font(Theme.Typography.caption)
                .foregroundStyle(.secondary)
        } header: {
            Text("播放页背景")
        }
    }
}
