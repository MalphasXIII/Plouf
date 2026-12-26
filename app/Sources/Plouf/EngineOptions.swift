import Foundation
import SwiftUI

/// The engine's own options, as the server that runs lists them (`/v1/engine-options`): it keeps
/// them for later starts, and starts its engine again as they change.
@MainActor @Observable
final class EngineOptions {
    struct Option: Decodable, Equatable, Identifiable, Sendable {
        struct Choice: Decodable, Equatable, Sendable { var value: String, label: String }
        var name: String, label: String, description: String, choices: [Choice]
        var value: String
        /// Whether it can't change: another option sets it (`chosen`), or the server's start did.
        var locked: Bool, chosen: Bool
        /// Held at its plain value because the model served is not a Qwen4; engines before 0.6.0 don't tell.
        var other_model: Bool?
        var gain: String?
        var id: String { name }
    }
    private struct Answer: Decodable { var options: [Option], restarting: Bool?, pending: Bool? }
    private struct Refusal: Decodable { struct Reason: Decodable { var message: String? }; var error: Reason? }

    private(set) var options: [Option] = []
    /// What the last change came to, where it didn't simply take.
    private(set) var note: String?
    private(set) var changing = false

    func load(_ settings: ServeSettings) async {
        guard let (data, response) = try? await URLSession.shared.data(for: settings.request("v1/engine-options")),
              (response as? HTTPURLResponse)?.statusCode == 200, let answer = try? JSONDecoder().decode(Answer.self, from: data) else { return }
        options = answer.options
    }

    func set(_ name: String, to value: String, _ settings: ServeSettings) async {
        guard !changing else { return }
        changing = true
        defer { changing = false }
        var request = settings.request("v1/engine-options")
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try? JSONEncoder().encode([name: value])
        guard let (data, response) = try? await URLSession.shared.data(for: request) else {
            note = "The server does not answer. Nothing changed."
            return
        }
        guard (200..<300).contains((response as? HTTPURLResponse)?.statusCode ?? 0), let answer = try? JSONDecoder().decode(Answer.self, from: data) else {
            note = (try? JSONDecoder().decode(Refusal.self, from: data))?.error?.message ?? "The server refused the change."
            return
        }
        options = answer.options
        note = answer.restarting == true ? "The engine starts again with it."
            : answer.pending == true ? "Kept. It applies the next time the engine starts." : nil
    }
}

/// The Server page's engine options: the choice of the MTP layer first, then the switches.
struct EngineOptionsSection: View {
    @Environment(AppState.self) private var state

    var body: some View {
        let engine = state.engine, server = state.server
        let ready = server.phase == .ready
        // One lane is what the fast settings, and the statistics, act on.
        let lanes = server.settings["--max-concurrent-requests"] ?? "4"
        GroupedSection {
            if ready, !engine.options.isEmpty {
                if lanes != "1" {
                    HStack(alignment: .firstTextBaseline, spacing: 10) {
                        Text("These act only with one request at a time, and the model runs with \(lanes).")
                            .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                        Spacer(minLength: 8)
                        if state.options["--max-concurrent-requests"] != "1" {
                            Button("Use One") { state.options["--max-concurrent-requests"] = "1" }
                        } else {
                            Text("Restart to apply").font(.callout).foregroundStyle(.tint)
                        }
                    }
                }
                ForEach(engine.options) { option in
                    if option.name == "mtp_layer" { LayerChoice(option: option) } else { EngineOptionRow(option: option) }
                }
            } else {
                Text(ready ? "Reading the engine’s options…" : "Start a model to see its engine’s options. Those chosen before are kept.")
                    .font(.callout).foregroundStyle(.secondary)
            }
        } header: {
            SectionTitle(text: "Engine")
        } footer: {
            if let note = engine.note { Text(note) } else if ready {
                Text("A change starts the engine again, which takes some seconds. The model’s own weights never change.")
            }
        }
        .disabled(engine.changing)
        .task(id: ready ? server.settings.port : 0) { if ready { await engine.load(server.settings) } }
    }
}

/// The MTP layer, as three cards of which one is taken.
private struct LayerChoice: View {
    @Environment(AppState.self) private var state
    let option: EngineOptions.Option
    private static let words = ["0": ("Original", "The model’s own layer"), "8": ("Rank 8", "Retrained, small"), "32": ("Rank 32", "Retrained, large")]

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(option.label)
            HStack(spacing: 8) {
                ForEach(option.choices, id: \.value) { choice in
                    let picked = choice.value == option.value, words = Self.words[choice.value] ?? (choice.label, "")
                    Button { Task { await state.engine.set(option.name, to: choice.value, state.server.settings) } } label: {
                        VStack(alignment: .leading, spacing: 3) {
                            HStack(spacing: 6) {
                                RoundedRectangle(cornerRadius: 1.5).fill(picked ? Theme.fill : Theme.empty).frame(width: 8, height: 8)
                                Text(words.0).fontWeight(.medium)
                            }
                            Text(words.1).font(.subheadline).foregroundStyle(.secondary)
                        }
                        .padding(10)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .overlay { RoundedRectangle(cornerRadius: 6).strokeBorder(picked ? Theme.gold : Theme.line, lineWidth: picked ? 1.5 : 1) }
                    }
                    .buttonStyle(HoverStyle(padding: EdgeInsets(), shape: AnyShape(.rect(cornerRadius: 6))))
                    .disabled(option.locked || picked)
                    .opacity(option.locked && !picked ? 0.5 : 1)
                    .accessibilityAddTraits(picked ? .isSelected : [])
                }
            }
            Text(option.description).font(.subheadline).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
        .padding(.vertical, 2)
    }
}

private struct EngineOptionRow: View {
    @Environment(AppState.self) private var state
    let option: EngineOptions.Option

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            LabeledContent {
                if option.locked {
                    Text("\(label(option.value)) · \(option.other_model == true ? "Qwen4 only" : option.chosen ? "set by Fastest" : "set at start")").font(.callout).foregroundStyle(.secondary)
                } else if option.choices.map(\.value) == ["0", "1"] {
                    Toggle("", isOn: Binding(get: { option.value == "1" }, set: { set($0 ? "1" : "0") }))
                        .labelsHidden().toggleStyle(.switch).controlSize(.mini)
                        .accessibilityLabel(option.label)
                } else {
                    PopupMenu(items: option.choices.map { PopupItem(id: $0.value, title: $0.label) }, chosen: option.value, choose: set) {
                        HStack(spacing: 5) { Text(label(option.value)); MenuChevron() }.padding(.horizontal, 6).padding(.vertical, 2)
                    }
                    .accessibilityLabel(option.label)
                }
            } label: {
                Text(option.label)
            }
            Text(option.description + (option.gain.map { " Measured: \($0)." } ?? ""))
                .font(.subheadline).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
    }

    private func label(_ value: String) -> String { option.choices.first { $0.value == value }?.label ?? value }
    private func set(_ value: String) { Task { await state.engine.set(option.name, to: value, state.server.settings) } }
}
