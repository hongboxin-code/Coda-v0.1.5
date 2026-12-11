import SwiftUI

/// 播放页动态背景的风格。
///
/// 流体与熔岩都是“模糊封面打底 + 壁纸颜色游走全屏”：底图只放大一点、极慢
/// 漂移，形状和颜色结构不变；游走的色块取的是封面固定点位的颜色，所以色相
/// 永远来自这张图。两套都不按节拍重启，音频只微调幅度。
enum PlayerBackdropStyle: String, CaseIterable, Identifiable {
    /// 经典：原有的 ArtworkFlow（镜头推拉 + 透镜）。
    case artworkFlow
    /// 流体：模糊封面 + 封面颜色缓慢游走。
    case fluid = "luminous"
    /// 熔岩：同样的底图压暗成岩体，色块当成发光岩浆流动。
    case lava

    /// 设置页与播放页共用的 UserDefaults 键。
    static let storageKey = "player.backdropStyle"

    var id: String { rawValue }

    var displayName: String {
        switch self {
        case .artworkFlow: return String(localized: "经典")
        case .fluid: return String(localized: "流体")
        case .lava: return String(localized: "熔岩")
        }
    }

    var detail: String {
        switch self {
        case .artworkFlow:
            return String(localized: "原有的镜头推拉，封面会随鼓点拉伸")
        case .fluid:
            return String(localized: "模糊封面当底，封面颜色在整个屏幕缓慢游走，不跟节拍")
        case .lava:
            return String(localized: "模糊封面当岩体，封面颜色化成岩浆在全屏流动，不跟节拍")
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
