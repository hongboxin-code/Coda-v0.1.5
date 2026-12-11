import SwiftUI

/// 播放页动态背景的风格。
///
/// 流体与熔岩都**不铺封面图**：底色是从封面提取的颜色渐变，只有取来的颜色
/// 在全屏游走；画面里看不到封面的轮廓或文字。两套都不按节拍重启，音频只微调
/// 幅度。
enum PlayerBackdropStyle: String, CaseIterable, Identifiable {
    /// 经典：原有的 ArtworkFlow（镜头推拉 + 透镜）。
    case artworkFlow
    /// 流体：封面取色的纯色底 + 封面颜色缓慢游走。
    case fluid = "luminous"
    /// 熔岩：深色底 + 封面颜色像岩浆一样全屏流动。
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
            return String(localized: "封面取色铺满屏幕缓慢游走，不铺图、不跟节拍")
        case .lava:
            return String(localized: "深色底上封面颜色像岩浆在全屏流动，不铺图、不跟节拍")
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
