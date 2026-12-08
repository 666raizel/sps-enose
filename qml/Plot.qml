import QtQuick

Rectangle {
    id: root
    color: "#ffffff"
    radius: 6
    border.color: "#d8dee9"
    border.width: 1

    property string title: ""
    property string xLabel: ""
    property string yLabel: ""
    property string label1: ""
    property string label2: ""
    property color color1: "#9ca3af"
    property color color2: "#1976d2"
    property real lineWidth1: 1.3
    property real lineWidth2: 1.9
    property var xs: []
    property var ys1: []
    property var ys2: []
    property string emptyMessage: "No signal loaded"

    onXsChanged: canvas.requestPaint()
    onYs1Changed: canvas.requestPaint()
    onYs2Changed: canvas.requestPaint()
    onTitleChanged: canvas.requestPaint()
    onXLabelChanged: canvas.requestPaint()
    onYLabelChanged: canvas.requestPaint()
    onWidthChanged: canvas.requestPaint()
    onHeightChanged: canvas.requestPaint()

    function requestRepaint() {
        canvas.requestPaint()
    }

    function niceStep(span, targetTicks) {
        if (span <= 0 || !isFinite(span))
            return 1.0
        var raw = span / Math.max(2, targetTicks)
        var mag = Math.pow(10, Math.floor(Math.log(raw) / Math.LN10))
        var norm = raw / mag
        var nice = 1.0
        if (norm < 1.5)
            nice = 1.0
        else if (norm < 3.2)
            nice = 2.0
        else if (norm < 7.0)
            nice = 5.0
        else
            nice = 10.0
        return nice * mag
    }

    function formatTick(v, step) {
        if (Math.abs(v) < 1e-11)
            v = 0.0
        var absS = Math.abs(step)
        if (absS >= 100.0 || (Math.abs(v) >= 10000.0))
            return Math.round(v).toString()
        if (absS >= 1.0) {
            if (Math.abs(v - Math.round(v)) < 1e-6)
                return Math.round(v).toString()
            return v.toFixed(1)
        }
        var dec = Math.min(5, Math.max(1, Math.ceil(-Math.log(absS) / Math.LN10)))
        return v.toFixed(dec)
    }

    Canvas {
        id: canvas
        anchors.fill: parent
        antialiasing: true
        renderTarget: Canvas.Image

        onPaint: {
            var ctx = getContext("2d")
            var W = width
            var H = height
            if (W <= 20 || H <= 20)
                return

            ctx.save()
            ctx.clearRect(0, 0, W, H)

            // Header: title (top-left) and legend (top-right)
            ctx.font = "bold 12px Arial"
            ctx.fillStyle = "#111827"
            ctx.textAlign = "left"
            ctx.textBaseline = "middle"
            ctx.fillText(root.title, 14, 17)

            var has1 = root.xs && root.ys1 && root.xs.length >= 2 && root.ys1.length === root.xs.length
            var has2 = has1 && root.ys2 && root.ys2.length === root.xs.length

            // Legend top-right
            ctx.font = "11px Arial"
            var lx = W - 14
            if (has2 && root.label2.length > 0) {
                var w2 = ctx.measureText(root.label2).width
                ctx.fillStyle = "#374151"
                ctx.textAlign = "right"
                ctx.fillText(root.label2, lx, 17)
                lx -= (w2 + 6)
                ctx.strokeStyle = root.color2
                ctx.lineWidth = 2.4
                ctx.beginPath()
                ctx.moveTo(lx - 14, 17)
                ctx.lineTo(lx, 17)
                ctx.stroke()
                lx -= 24
            }
            if (root.label1.length > 0 && has1) {
                var w1 = ctx.measureText(root.label1).width
                ctx.fillStyle = "#374151"
                ctx.textAlign = "right"
                ctx.fillText(root.label1, lx, 17)
                lx -= (w1 + 6)
                ctx.strokeStyle = root.color1
                ctx.lineWidth = 2.2
                ctx.beginPath()
                ctx.moveTo(lx - 14, 17)
                ctx.lineTo(lx, 17)
                ctx.stroke()
            }

            var padL = 56
            var padR = 16
            var padT = 32
            var padB = 36
            var pw = W - padL - padR
            var ph = H - padT - padB
            if (pw <= 10 || ph <= 10) {
                ctx.restore()
                return
            }

            // Plot frame background
            ctx.fillStyle = "#fcfdff"
            ctx.fillRect(padL, padT, pw, ph)

            if (!has1) {
                ctx.strokeStyle = "#cbd5e1"
                ctx.lineWidth = 1.0
                ctx.strokeRect(padL, padT, pw, ph)
                ctx.fillStyle = "#6b7280"
                ctx.font = "12px Arial"
                ctx.textAlign = "center"
                ctx.textBaseline = "middle"
                ctx.fillText(root.emptyMessage, padL + pw * 0.5, padT + ph * 0.5)
                ctx.restore()
                return
            }

            var n = root.xs.length
            var xmin = Infinity, xmax = -Infinity
            var ymin = Infinity, ymax = -Infinity
            for (var i = 0; i < n; ++i) {
                var xv = root.xs[i]
                var y1 = root.ys1[i]
                if (isFinite(xv)) {
                    if (xv < xmin) xmin = xv
                    if (xv > xmax) xmax = xv
                }
                if (isFinite(y1)) {
                    if (y1 < ymin) ymin = y1
                    if (y1 > ymax) ymax = y1
                }
                if (has2) {
                    var y2 = root.ys2[i]
                    if (isFinite(y2)) {
                        if (y2 < ymin) ymin = y2
                        if (y2 > ymax) ymax = y2
                    }
                }
            }
            if (!isFinite(xmin) || !isFinite(ymin)) {
                ctx.restore()
                return
            }
            if (xmax <= xmin) {
                xmin -= 0.5
                xmax += 0.5
            }
            if (ymax <= ymin) {
                var d0 = Math.max(1.0, Math.abs(ymin) * 0.05)
                ymin -= d0
                ymax += d0
            } else {
                var ypad = (ymax - ymin) * 0.06
                ymin -= ypad
                ymax += ypad
            }

            var xStep = root.niceStep(xmax - xmin, Math.max(4, Math.floor(pw / 95)))
            var yStep = root.niceStep(ymax - ymin, Math.max(3, Math.floor(ph / 48)))

            // Grid and X ticks
            ctx.font = "10px Arial"
            ctx.lineWidth = 1.0
            var xFirst = Math.ceil(xmin / xStep) * xStep
            for (var xt = xFirst; xt <= xmax + 1e-9 * xStep; xt += xStep) {
                var px = padL + ((xt - xmin) / (xmax - xmin)) * pw
                if (px < padL - 0.5 || px > padL + pw + 0.5)
                    continue
                ctx.strokeStyle = "#e5e7eb"
                ctx.beginPath()
                ctx.moveTo(px, padT)
                ctx.lineTo(px, padT + ph)
                ctx.stroke()

                ctx.fillStyle = "#4b5563"
                ctx.textAlign = "center"
                ctx.textBaseline = "top"
                ctx.fillText(root.formatTick(xt, xStep), px, padT + ph + 5)
            }

            // Grid and Y ticks
            var yFirst = Math.ceil(ymin / yStep) * yStep
            for (var yt = yFirst; yt <= ymax + 1e-9 * yStep; yt += yStep) {
                var py = padT + ph - ((yt - ymin) / (ymax - ymin)) * ph
                if (py < padT - 0.5 || py > padT + ph + 0.5)
                    continue
                ctx.strokeStyle = "#e5e7eb"
                ctx.beginPath()
                ctx.moveTo(padL, py)
                ctx.lineTo(padL + pw, py)
                ctx.stroke()

                ctx.fillStyle = "#4b5563"
                ctx.textAlign = "right"
                ctx.textBaseline = "middle"
                ctx.fillText(root.formatTick(yt, yStep), padL - 6, py)
            }

            // Clip and draw polylines
            ctx.save()
            ctx.beginPath()
            ctx.rect(padL, padT, pw, ph)
            ctx.clip()

            function drawSeries(ys, strokeColor, lw) {
                ctx.strokeStyle = strokeColor
                ctx.lineWidth = lw
                ctx.lineJoin = "round"
                ctx.beginPath()
                var started = false
                var stride = n > 4500 ? Math.floor(n / 2500) : 1
                for (var k = 0; k < n; k += stride) {
                    var xk = root.xs[k]
                    var yk = ys[k]
                    if (!isFinite(xk) || !isFinite(yk))
                        continue
                    var sx = padL + ((xk - xmin) / (xmax - xmin)) * pw
                    var sy = padT + ph - ((yk - ymin) / (ymax - ymin)) * ph
                    if (!started) {
                        ctx.moveTo(sx, sy)
                        started = true
                    } else {
                        ctx.lineTo(sx, sy)
                    }
                }
                if (stride > 1 && isFinite(root.xs[n - 1]) && isFinite(ys[n - 1])) {
                    var sxL = padL + ((root.xs[n - 1] - xmin) / (xmax - xmin)) * pw
                    var syL = padT + ph - ((ys[n - 1] - ymin) / (ymax - ymin)) * ph
                    ctx.lineTo(sxL, syL)
                }
                ctx.stroke()
            }

            drawSeries(root.ys1, root.color1, root.lineWidth1)
            if (has2)
                drawSeries(root.ys2, root.color2, root.lineWidth2)
            ctx.restore()

            // Crisp plot border
            ctx.strokeStyle = "#94a3b8"
            ctx.lineWidth = 1.0
            ctx.strokeRect(padL, padT, pw, ph)

            // Axis labels
            ctx.fillStyle = "#374151"
            ctx.font = "10.5px Arial"
            if (root.xLabel.length > 0) {
                ctx.textAlign = "center"
                ctx.textBaseline = "bottom"
                ctx.fillText(root.xLabel, padL + pw * 0.5, H - 3)
            }
            if (root.yLabel.length > 0) {
                ctx.save()
                ctx.translate(13, padT + ph * 0.5)
                ctx.rotate(-Math.PI * 0.5)
                ctx.textAlign = "center"
                ctx.textBaseline = "middle"
                ctx.fillText(root.yLabel, 0, 0)
                ctx.restore()
            }

            ctx.restore()
        }
    }
}
