import QtQuick
import QtQuick.Layouts
import Quickshell
import Quickshell.Io
import Quickshell.Wayland
import qs.Commons
import qs.Commons as Commons
import qs.Ui

Panel {
  id: root
  moduleName: "byte-hnet.trainer"
  ipcTarget: "byte-hnet.trainer"
  manageIpc: false

  readonly property string home: Quickshell.env("HOME")
  readonly property string ctlBin: home + "/.local/bin/hnet-ctl"
  readonly property string tuiBin: home + "/.local/bin/hnet-tui"
  readonly property string statePath: home + "/.local/state/byte-hnet/state.json"
  readonly property int refreshMs: Math.max(2000, Number(setting("refreshIntervalSec", 5)) * 1000)

  readonly property color foreground: bar ? bar.foreground : Commons.Color.foreground
  readonly property color accent: Commons.Color.accent
  readonly property color urgent: bar ? bar.urgent : Commons.Color.urgent
  readonly property color dim: Qt.darker(foreground, 1.55)
  readonly property string fontFamily: bar ? bar.fontFamily : Style.font.family

  property var st: ({})
  property bool actionBusy: false

  readonly property string mode: String(st.mode || "idle")
  readonly property bool localRunning: st.local_running === true
  readonly property bool cloudActive: st.cloud_active === true
  readonly property bool idleAutoEnabled: st.idle_auto_enabled === true
  readonly property int idleTimeoutMin: Math.max(1, Number(st.idle_timeout_min || 10))
  readonly property real pct: Math.max(0, Math.min(100, Number(st.pct || 0)))
  readonly property int stepCount: Number(st.step || 0)
  readonly property int maxSteps: Math.max(1, Number(st.max_steps || 210000))
  readonly property real totalGb: Number(st.total_gb || 0)
  readonly property real targetGb: Number(st.target_gb || 55.05)
  readonly property real kbPerSec: Number(st.kb_per_sec || 0)
  readonly property string busyAction: String(st.busy_action || "")
  readonly property string lastError: String(st.last_error || "")
  readonly property string lastMessage: String(st.last_message || "")

  readonly property bool isActiveTraining: mode === "local" || mode === "local-idle" || mode === "cloud" || mode === "syncing" || mode === "preparing"

  readonly property string barGlyph: {
    if (mode === "cloud") return "\udb80\udd5f"       // nf-md-cloud
    if (mode === "syncing" || mode === "preparing") return "\udb81\udc50" // nf-md-refresh
    return "\udb81\udea9"                              // nf-md-robot
  }

  readonly property string barLabel: {
    if (mode === "local" || mode === "local-idle" || mode === "cloud") {
      return Math.round(pct) + "%"
    }
    if (mode === "syncing" || mode === "preparing") return "..."
    if (idleAutoEnabled) return "Zzz"
    return ""
  }

  readonly property string modeDisplay: {
    if (mode === "local") return "LOCAL RTX 5090"
    if (mode === "local-idle") return "LOCAL (AUTO-IDLE)"
    if (mode === "cloud") return "CLOUD " + String(st.colab_gpu || "H100")
    if (mode === "syncing") return busyAction !== "" ? busyAction.toUpperCase() : "SYNCING"
    if (mode === "preparing") return "PREPARING DATA"
    if (idleAutoEnabled) return "IDLE-ARMED (" + idleTimeoutMin + "m)"
    return "STOPPED"
  }

  readonly property string valBpbText: {
    if (st.val_bpb !== undefined && st.val_bpb !== null) return Number(st.val_bpb).toFixed(4)
    if (st.train_bpb !== undefined && st.train_bpb !== null) return Number(st.train_bpb).toFixed(4) + " (tr)"
    return "n/a"
  }

  readonly property string gpuLine: {
    var g = st.gpu
    if (!g || !g.available) return "GPU: unavailable"
    return "RTX 5090 · " + Number(g.util_pct || 0) + "% · "
      + Number(g.vram_used_gb || 0).toFixed(1) + "/" + Math.round(Number(g.vram_total_gb || 32)) + "G · "
      + Number(g.temp_c || 0) + "°C"
  }

  readonly property string cloudLine: {
    var bal = st.cloud_cu_balance !== undefined && st.cloud_cu_balance !== null
      ? Number(st.cloud_cu_balance).toFixed(0) + " CUs"
      : "tap Refresh"
    var drv = st.drive_ready === true ? "Drive OK (0-CU sync)" : "Drive: hnet-ctl drive-auth"
    return "Colab: " + (cloudActive ? "ACTIVE" : "stopped") + " · " + bal + " · " + drv
  }

  function refresh() {
    if (!statusProc.running) statusProc.running = true
  }

  function runCtl(args) {
    if (actionProc.running) return
    actionBusy = true
    actionProc.command = [root.ctlBin].concat(args)
    actionProc.running = true
  }

  function openTui() {
    root.close()
    Quickshell.execDetached(["omarchy-launch-terminal", root.tuiBin])
  }

  function stepIdleTimeout(delta) {
    var presets = [1, 3, 5, 10, 15, 20, 30, 60]
    var cur = root.idleTimeoutMin
    var target = cur
    if (delta > 0) {
      for (var i = 0; i < presets.length; i++) {
        if (presets[i] > cur) { target = presets[i]; break }
      }
    } else {
      for (var j = presets.length - 1; j >= 0; j--) {
        if (presets[j] < cur) { target = presets[j]; break }
      }
    }
    if (target !== cur) runCtl(["idle-minutes", String(target)])
  }

  ShellIpc {
    target: "byte-hnet.trainer"
    function open() { root.open() }
    function close() { root.close() }
    function toggle() { root.toggle() }
    function refresh() { root.refresh() }
  }

  // Native Wayland idle detector: starts local RTX 5090 after N min idle when Auto-Idle is ON,
  // and cleanly saves latest.pt + releases the GPU the instant you return.
  IdleMonitor {
    id: idleMonitor
    enabled: root.idleAutoEnabled
    timeout: Math.max(60, root.idleTimeoutMin * 60)
    respectInhibitors: true
    onIsIdleChanged: {
      if (!root.idleAutoEnabled) return
      if (idleMonitor.isIdle) {
        if (!idleHookProc.running) {
          idleHookProc.command = [root.ctlBin, "idle-enter"]
          idleHookProc.running = true
        }
      } else {
        if (!idleHookProc.running) {
          idleHookProc.command = [root.ctlBin, "idle-wake"]
          idleHookProc.running = true
        }
      }
    }
  }

  Process {
    id: statusProc
    command: [root.ctlBin, "status", "--json"]
    stdout: StdioCollector {
      waitForEnd: true
      onStreamFinished: {
        try {
          var parsed = JSON.parse(text)
          if (parsed && typeof parsed === "object") root.st = parsed
        } catch (e) {}
      }
    }
  }

  Process {
    id: actionProc
    onExited: {
      root.actionBusy = false
      root.refresh()
    }
  }

  Process {
    id: idleHookProc
    onExited: root.refresh()
  }

  FileView {
    id: stateWatcher
    path: root.statePath
    watchChanges: true
    printErrors: false
    onFileChanged: root.refresh()
  }

  Timer {
    interval: root.opened ? 2000 : root.refreshMs
    running: true
    repeat: true
    onTriggered: root.refresh()
  }

  Component.onCompleted: root.refresh()
  onOpenedChanged: if (opened) root.refresh()

  implicitWidth: button.implicitWidth
  implicitHeight: button.implicitHeight

  BarIconButton {
    id: button
    anchors.fill: parent
    bar: root.bar
    text: root.barGlyph
    labelText: !vertical ? root.barLabel : ""
    slotSize: Style.bar.iconSlot * (root.barLabel !== "" && !vertical ? 2.2 : 1)
    active: root.isActiveTraining || root.idleAutoEnabled
    useActiveColor: root.isActiveTraining
    activeColor: root.accent
    foreground: (root.isActiveTraining || root.idleAutoEnabled) ? root.barForeground : Qt.darker(root.barForeground, 1.55)
    tooltipText: "byte-hnet: " + root.modeDisplay + " (" + Math.round(root.pct) + "%) — Click: panel · Right-click: TUI"
    onPressed: function(b) {
      if (b === Qt.RightButton) root.openTui()
      else root.toggle()
    }
  }

  KeyboardPanel {
    id: panel
    anchorItem: button
    owner: root
    bar: root.bar
    open: root.opened
    focusTarget: panel.loadedContent
    contentWidth: panel.fittedContentWidth(Style.space(380))
    contentHeight: panel.fittedContentHeight(panel.loadedContentHeight)

    content: PanelKeyCatcher {
      id: keyCatcher
      anchors.fill: parent
      implicitHeight: col.implicitHeight
      onCloseRequested: root.close()
      onTabRequested: function(direction) { root.switchPanel(direction) }

      Column {
        id: col
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.top: parent.top
        spacing: Style.space(12)

        // --- Hero Header ---
        Item {
          width: parent.width
          implicitHeight: Math.max(heroIcon.implicitHeight, heroTitles.implicitHeight, heroPct.implicitHeight)

          Text {
            id: heroIcon
            textFormat: Text.PlainText
            text: root.barGlyph
            color: root.isActiveTraining ? root.accent : root.foreground
            font.family: root.fontFamily
            font.pixelSize: Style.font.display
            anchors.left: parent.left
            anchors.verticalCenter: parent.verticalCenter
          }

          Column {
            id: heroTitles
            anchors.left: heroIcon.right
            anchors.leftMargin: Style.space(12)
            anchors.right: heroPct.left
            anchors.rightMargin: Style.space(8)
            anchors.verticalCenter: parent.verticalCenter
            spacing: Style.space(2)

            Text {
              textFormat: Text.PlainText
              text: "byte-hnet C4 · 565M"
              color: root.foreground
              font.family: root.fontFamily
              font.pixelSize: Style.font.title
              font.bold: true
              elide: Text.ElideRight
              width: parent.width
            }

            Text {
              textFormat: Text.PlainText
              text: root.modeDisplay
              color: root.isActiveTraining ? root.accent : root.dim
              font.family: root.fontFamily
              font.pixelSize: Style.font.caption
              font.bold: true
              elide: Text.ElideRight
              width: parent.width
            }
          }

          Text {
            id: heroPct
            textFormat: Text.PlainText
            text: root.pct.toFixed(1) + "%"
            color: root.foreground
            font.family: root.fontFamily
            font.pixelSize: Style.font.title
            font.bold: true
            anchors.right: parent.right
            anchors.verticalCenter: parent.verticalCenter
          }
        }

        // --- Progress Bar ---
        Rectangle {
          width: parent.width
          height: Style.space(6)
          radius: Style.cornerRadius > 0 ? height / 2 : 0
          color: Style.normalFillFor(root.foreground, root.accent)

          Rectangle {
            width: Math.max(0, Math.min(parent.width, parent.width * (root.pct / 100.0)))
            height: parent.height
            radius: parent.radius
            color: root.accent
            Behavior on width { NumberAnimation { duration: Style.duration(180); easing.type: Easing.OutCubic } }
          }
        }

        // --- Live Stats ---
        Column {
          width: parent.width
          spacing: Style.space(4)

          Text {
            textFormat: Text.PlainText
            text: "Step " + root.stepCount + " / " + root.maxSteps + " · "
              + root.totalGb.toFixed(2) + " / " + root.targetGb.toFixed(0) + " GB · "
              + Math.round(root.kbPerSec) + " KB/s"
            color: root.foreground
            font.family: root.fontFamily
            font.pixelSize: Style.font.caption
            width: parent.width
            elide: Text.ElideRight
          }

          Text {
            textFormat: Text.PlainText
            text: "BPB: " + root.valBpbText + "  |  " + root.gpuLine
            color: root.dim
            font.family: root.fontFamily
            font.pixelSize: Style.font.caption
            width: parent.width
            elide: Text.ElideRight
          }

          Text {
            textFormat: Text.PlainText
            text: root.cloudLine
            color: root.dim
            font.family: root.fontFamily
            font.pixelSize: Style.font.caption
            width: parent.width
            elide: Text.ElideRight
          }
        }

        PanelSeparator { width: parent.width }

        // --- Auto-Idle Mode Toggle & Timeout ---
        Item {
          width: parent.width
          implicitHeight: Math.max(idleLabelCol.implicitHeight, idleControls.implicitHeight)

          Column {
            id: idleLabelCol
            anchors.left: parent.left
            anchors.right: idleControls.left
            anchors.rightMargin: Style.space(8)
            anchors.verticalCenter: parent.verticalCenter
            spacing: Style.space(2)

            Text {
              textFormat: Text.PlainText
              text: "Auto-Idle Local (" + root.idleTimeoutMin + "m)"
              color: root.foreground
              font.family: root.fontFamily
              font.pixelSize: Style.font.body
              font.bold: true
            }
            Text {
              textFormat: Text.PlainText
              text: "Train on 5090 when idle, pause on wake"
              color: root.dim
              font.family: root.fontFamily
              font.pixelSize: Style.font.caption
              elide: Text.ElideRight
              width: parent.width
            }
          }

          Row {
            id: idleControls
            anchors.right: parent.right
            anchors.verticalCenter: parent.verticalCenter
            spacing: Style.space(4)

            PanelActionButton {
              iconText: "−"
              tooltipText: "Shorter idle delay"
              foreground: root.foreground
              bordered: true
              onClicked: root.stepIdleTimeout(-1)
            }
            PanelActionButton {
              iconText: "+"
              tooltipText: "Longer idle delay"
              foreground: root.foreground
              bordered: true
              onClicked: root.stepIdleTimeout(1)
            }
            ToggleSwitch {
              checked: root.idleAutoEnabled
              busy: root.actionBusy
              foreground: root.foreground
              accent: root.accent
              onToggled: root.runCtl(["idle-toggle"])
            }
          }
        }

        PanelSeparator { width: parent.width }

        // --- Quick Actions ---
        PanelSectionHeader { text: "TRAINING CONTROLS"; foreground: root.foreground }

        GridLayout {
          width: parent.width
          columns: 2
          columnSpacing: Style.space(8)
          rowSpacing: Style.space(8)

          Button {
            Layout.fillWidth: true
            text: root.localRunning ? "Stop Local" : "Start Local"
            iconText: root.localRunning ? "\udb81\udcdb" : "\udb81\udc0a"
            bordered: true
            selected: root.localRunning
            foreground: root.foreground
            accent: root.accent
            onClicked: root.runCtl(["local-toggle"])
          }

          Button {
            Layout.fillWidth: true
            text: "Open TUI"
            iconText: "\udb80\udd8d"
            bordered: true
            foreground: root.foreground
            accent: root.accent
            onClicked: root.openTui()
          }

          Button {
            Layout.fillWidth: true
            text: "→ Drive / Cloud"
            iconText: "\udb80\udd63"
            bordered: true
            selected: root.cloudActive
            foreground: root.foreground
            accent: root.accent
            onClicked: root.runCtl(["switch-to-cloud"])
          }

          Button {
            Layout.fillWidth: true
            text: "← Pull Drive"
            iconText: "\udb80\udd62"
            bordered: true
            foreground: root.foreground
            accent: root.accent
            onClicked: root.runCtl(["cloud-stop"])
          }
        }

        // --- Status / Error Line ---
        Text {
          visible: root.lastError !== "" || root.lastMessage !== ""
          textFormat: Text.PlainText
          text: root.lastError !== "" ? ("! " + root.lastError) : root.lastMessage
          color: root.lastError !== "" ? root.urgent : root.dim
          font.family: root.fontFamily
          font.pixelSize: Style.font.caption
          wrapMode: Text.Wrap
          width: parent.width
        }
      }
    }
  }
}
