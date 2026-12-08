import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Dialogs
import com.its.enose 1.0

ApplicationWindow {
    id: win
    visible: true
    width: 1280
    height: 760
    minimumWidth: 1024
    minimumHeight: 660
    color: "#1b1f27"
    title: "E-Nose Signal Lab — " + backend.fileName + " [" + backend.backendName + "]"

    property bool ready: false

    readonly property var filterItems: [
        { key: "none",            label: "None (pass-through)" },
        { key: "moving_average",  label: "Moving average (FIR)" },
        { key: "gaussian",        label: "Gaussian kernel (FIR)" },
        { key: "savgol",          label: "Savitzky-Golay polynomial" },
        { key: "fir_lowpass",     label: "Windowed FIR low-pass" },
        { key: "fir_highpass",    label: "Windowed FIR high-pass" },
        { key: "fir_bandstop",    label: "Windowed FIR band-stop" },
        { key: "butter_lowpass",  label: "Butterworth IIR low-pass" },
        { key: "butter_highpass", label: "Butterworth IIR high-pass" },
        { key: "median",          label: "Median filter (non-linear)" },
        { key: "hampel",          label: "Hampel outlier filter" }
    ]

    readonly property var filterLabels: [
        "None (pass-through)",
        "Moving average (FIR)",
        "Gaussian kernel (FIR)",
        "Savitzky-Golay polynomial",
        "Windowed FIR low-pass",
        "Windowed FIR high-pass",
        "Windowed FIR band-stop",
        "Butterworth IIR low-pass",
        "Butterworth IIR high-pass",
        "Median filter (non-linear)",
        "Hampel outlier filter"
    ]

    property string fkey: filterBox.currentIndex >= 0 && filterBox.currentIndex < filterItems.length
                          ? filterItems[filterBox.currentIndex].key : "butter_lowpass"

    readonly property bool usesSize: fkey === "moving_average" || fkey === "savgol" ||
                                     fkey === "fir_lowpass" || fkey === "fir_highpass" ||
                                     fkey === "fir_bandstop" || fkey === "median" || fkey === "hampel"
    readonly property bool usesCutoff: fkey === "fir_lowpass" || fkey === "fir_highpass" ||
                                       fkey === "fir_bandstop" || fkey === "butter_lowpass" ||
                                       fkey === "butter_highpass"
    readonly property bool usesOrder: fkey === "butter_lowpass" || fkey === "butter_highpass" ||
                                      fkey === "savgol"
    readonly property bool usesSigma: fkey === "gaussian" || fkey === "hampel"
    readonly property bool usesZeroPhase: fkey !== "none" && fkey !== "median" && fkey !== "hampel"

    Backend {
        id: backend
    }

    function scheduleProcess() {
        if (win.ready)
            debounce.restart()
    }

    function runProcessNow() {
        var ch = Math.max(0, chanBox.currentIndex)
        backend.setBaseLen(nBaseBox.value)
        backend.process(
            ch,
            baseBox.currentText,
            win.fkey,
            sizeBox.value,
            cutSlider.value,
            orderBox.value,
            sigmaSlider.value,
            phaseBox.checked,
            winBox.currentText
        )
        plotTime.requestRepaint()
        plotSpec.requestRepaint()
        plotResp.requestRepaint()
    }

    Timer {
        id: debounce
        interval: 80
        repeat: false
        onTriggered: win.runProcessNow()
    }

    FileDialog {
        id: openDialog
        title: "Open Unified E-Nose CSV"
        currentFolder: backend.sampleDirUrl
        nameFilters: ["CSV files (*.csv)", "All files (*)"]
        onAccepted: {
            win.ready = false
            if (backend.openFile(selectedFile.toString())) {
                chanBox.currentIndex = 0
            }
            win.ready = true
            win.runProcessNow()
        }
    }

    FileDialog {
        id: saveDialog
        title: "Export Filtered Signal CSV"
        fileMode: FileDialog.SaveFile
        currentFolder: backend.exportDirUrl
        nameFilters: ["CSV files (*.csv)"]
        defaultSuffix: "csv"
        onAccepted: {
            backend.saveCsv(selectedFile.toString())
        }
    }

    ColumnLayout {
        anchors.fill: parent
        spacing: 0

        // Top Dark Navy Header Bar (Bab 6 Gambar 6.2)
        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: 44
            color: "#18355e"

            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 12
                anchors.rightMargin: 12
                spacing: 10

                Text {
                    text: "E-Nose Signal Lab"
                    color: "#ffffff"
                    font.pixelSize: 15
                    font.bold: true
                }

                Button {
                    id: openBtn
                    text: "Open CSV..."
                    implicitHeight: 28
                    onClicked: openDialog.open()
                }

                Text {
                    text: backend.fileName
                    color: "#dbeafe"
                    font.pixelSize: 12
                    elide: Text.ElideMiddle
                    Layout.fillWidth: true
                }

                Text {
                    text: "Channel"
                    color: "#e2e8f0"
                    font.pixelSize: 12
                }

                ComboBox {
                    id: chanBox
                    model: backend.channels
                    implicitWidth: 135
                    implicitHeight: 28
                    onActivated: win.scheduleProcess()
                }

                Text {
                    text: "Engine"
                    color: "#e2e8f0"
                    font.pixelSize: 12
                }

                ComboBox {
                    id: engineBox
                    model: backend.engines
                    implicitWidth: 155
                    implicitHeight: 28
                    onActivated: {
                        backend.setEngine(currentText)
                        win.scheduleProcess()
                    }
                }
            }
        }

        // Main Split Content
        RowLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.margins: 8
            spacing: 8

            // Left Control & Feature Panel
            Rectangle {
                Layout.preferredWidth: 336
                Layout.minimumWidth: 320
                Layout.maximumWidth: 350
                Layout.fillHeight: true
                color: "#ffffff"
                radius: 6
                border.color: "#d8dee9"
                border.width: 1
                clip: true

                ColumnLayout {
                    anchors.fill: parent
                    anchors.margins: 11
                    spacing: 6

                    // 1. Baseline manipulation
                    Text {
                        text: "1  Baseline manipulation"
                        font.pixelSize: 12
                        font.bold: true
                        color: "#111827"
                    }

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 6

                        ComboBox {
                            id: baseBox
                            Layout.fillWidth: true
                            implicitHeight: 28
                            model: ["none", "difference", "relative", "fractional"]
                            onActivated: win.scheduleProcess()
                        }

                        SpinBox {
                            id: nBaseBox
                            from: 1
                            to: 500
                            value: 10
                            editable: true
                            implicitWidth: 96
                            implicitHeight: 28
                            onValueModified: win.scheduleProcess()
                        }
                    }

                    Rectangle { Layout.fillWidth: true; height: 1; color: "#e5e7eb" }

                    // 2. Filter
                    Text {
                        text: "2  Filter"
                        font.pixelSize: 12
                        font.bold: true
                        color: "#111827"
                    }

                    ComboBox {
                        id: filterBox
                        Layout.fillWidth: true
                        implicitHeight: 28
                        model: win.filterLabels
                        onActivated: win.scheduleProcess()
                    }

                    // Cut-off slider + Hz readout
                    ColumnLayout {
                        Layout.fillWidth: true
                        spacing: 1
                        opacity: win.usesCutoff ? 1.0 : 0.45

                        Text {
                            text: "Cut-off   " + cutSlider.value.toFixed(3) + " x Nyquist = " +
                                  (cutSlider.value * backend.fs * 0.5).toFixed(4) + " " + backend.freqUnit
                            font.pixelSize: 11
                            color: "#374151"
                        }

                        Slider {
                            id: cutSlider
                            Layout.fillWidth: true
                            implicitHeight: 22
                            from: 0.01
                            to: 0.95
                            stepSize: 0.005
                            value: 0.10
                            enabled: win.usesCutoff
                            onMoved: win.scheduleProcess()
                        }
                    }

                    // Size/Window and Order rows (compact, never overflows panel width)
                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 6

                        Text {
                            text: "Size"
                            font.pixelSize: 11
                            color: "#374151"
                            opacity: win.usesSize ? 1.0 : 0.45
                        }

                        SpinBox {
                            id: sizeBox
                            from: 3
                            to: 201
                            stepSize: 2
                            value: 15
                            editable: true
                            enabled: win.usesSize
                            opacity: win.usesSize ? 1.0 : 0.45
                            implicitWidth: 104
                            implicitHeight: 26
                            onValueModified: win.scheduleProcess()
                        }

                        Item { Layout.fillWidth: true }

                        Text {
                            text: "Order"
                            font.pixelSize: 11
                            color: "#374151"
                            opacity: win.usesOrder ? 1.0 : 0.45
                        }

                        SpinBox {
                            id: orderBox
                            from: 1
                            to: 10
                            value: 4
                            editable: true
                            enabled: win.usesOrder
                            opacity: win.usesOrder ? 1.0 : 0.45
                            implicitWidth: 96
                            implicitHeight: 26
                            onValueModified: win.scheduleProcess()
                        }
                    }

                    // Sigma slider row
                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 6
                        opacity: win.usesSigma ? 1.0 : 0.45

                        Text {
                            text: "Sigma: " + sigmaSlider.value.toFixed(1)
                            font.pixelSize: 11
                            color: "#374151"
                            Layout.preferredWidth: 68
                        }

                        Slider {
                            id: sigmaSlider
                            Layout.fillWidth: true
                            implicitHeight: 20
                            from: 0.5
                            to: 25.0
                            stepSize: 0.5
                            value: 3.0
                            enabled: win.usesSigma
                            onMoved: win.scheduleProcess()
                        }
                    }

                    CheckBox {
                        id: phaseBox
                        text: "Zero phase (filtfilt)"
                        checked: true
                        enabled: win.usesZeroPhase
                        opacity: win.usesZeroPhase ? 1.0 : 0.45
                        implicitHeight: 24
                        font.pixelSize: 11
                        onToggled: win.scheduleProcess()
                    }

                    Rectangle { Layout.fillWidth: true; height: 1; color: "#e5e7eb" }

                    // 3. Spectrum window + Export CSV
                    Text {
                        text: "3  Spectrum window"
                        font.pixelSize: 12
                        font.bold: true
                        color: "#111827"
                    }

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 6

                        ComboBox {
                            id: winBox
                            Layout.fillWidth: true
                            implicitHeight: 28
                            model: ["rect", "hann", "hamming", "blackman"]
                            currentIndex: 1
                            onActivated: win.scheduleProcess()
                        }

                        Button {
                            id: exportBtn
                            text: "Export CSV"
                            implicitHeight: 28
                            onClicked: saveDialog.open()
                        }
                    }

                    Rectangle { Layout.fillWidth: true; height: 1; color: "#e5e7eb" }

                    // Features of the filtered signal
                    Text {
                        text: "Features of the filtered signal"
                        font.pixelSize: 12
                        font.bold: true
                        color: "#111827"
                    }

                    Rectangle {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        color: "#f4f6f9"
                        radius: 4
                        border.color: "#dde3ea"
                        border.width: 1

                        Text {
                            anchors.fill: parent
                            anchors.margins: 8
                            text: backend.featureText
                            font.family: "Consolas"
                            font.pixelSize: 11
                            color: "#1f2937"
                            verticalAlignment: Text.AlignTop
                        }
                    }

                    Text {
                        Layout.fillWidth: true
                        text: backend.status
                        font.pixelSize: 10
                        color: "#4b5563"
                        wrapMode: Text.Wrap
                    }
                }
            }

            // Right 3-Plot Panel
            ColumnLayout {
                Layout.fillWidth: true
                Layout.fillHeight: true
                spacing: 8

                Plot {
                    id: plotTime
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    Layout.preferredHeight: 380
                    title: "Time domain"
                    xLabel: backend.timeLabel
                    yLabel: "signal"
                    label1: "after baseline"
                    label2: "filtered"
                    color1: "#9ca3af"
                    color2: "#1976d2"
                    xs: backend.timeAxis
                    ys1: backend.rawData
                    ys2: backend.filtData
                }

                RowLayout {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    Layout.preferredHeight: 290
                    spacing: 8

                    Plot {
                        id: plotSpec
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        title: "Amplitude spectrum (FFT, " + winBox.currentText + " window)"
                        xLabel: backend.freqLabel
                        yLabel: "|X| (dB)"
                        label1: "before"
                        label2: "after"
                        color1: "#9ca3af"
                        color2: "#1976d2"
                        xs: backend.specF
                        ys1: backend.specX
                        ys2: backend.specY
                    }

                    Plot {
                        id: plotResp
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        title: "Filter magnitude response"
                        xLabel: backend.freqLabel
                        yLabel: "dB"
                        label1: "|H(f)|"
                        label2: ""
                        color1: "#1976d2"
                        lineWidth1: 1.9
                        xs: backend.respF
                        ys1: backend.respDb
                        ys2: []
                        emptyMessage: "Non-linear filter (|H(f)| undefined)"
                    }
                }
            }
        }
    }

    Component.onCompleted: {
        // Set initial Engine, Baseline, Filter, and parameters from backend CLI configuration
        var engIdx = backend.engines.indexOf(backend.backendName)
        if (engIdx >= 0)
            engineBox.currentIndex = engIdx

        var bModes = ["none", "difference", "relative", "fractional"]
        var bIdx = bModes.indexOf(backend.initBaseline)
        if (bIdx >= 0)
            baseBox.currentIndex = bIdx
        nBaseBox.value = backend.initNBase

        for (var i = 0; i < filterItems.length; ++i) {
            if (filterItems[i].key === backend.initFilter) {
                filterBox.currentIndex = i
                break
            }
        }
        sizeBox.value = backend.initSize
        cutSlider.value = backend.initCutoff
        orderBox.value = backend.initOrder
        sigmaSlider.value = backend.initSigma
        phaseBox.checked = backend.initZeroPhase

        var wModes = ["rect", "hann", "hamming", "blackman"]
        var wIdx = wModes.indexOf(backend.initWindow)
        if (wIdx >= 0)
            winBox.currentIndex = wIdx

        var initPath = backend.initialFile()
        if (initPath.length > 0) {
            backend.openFile(initPath)
        }
        var chIdx = backend.resolveInitChannel()
        if (chIdx >= 0 && chIdx < backend.channels.length)
            chanBox.currentIndex = chIdx

        win.ready = true
        win.runProcessNow()
    }
}
