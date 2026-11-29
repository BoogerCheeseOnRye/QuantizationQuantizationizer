/* Minimal, dependency-free SVG charts for The Bat documentation.
   Everything is drawn from docs/data/results.js so the pages work offline. */
(function () {
  "use strict";

  var NS = "http://www.w3.org/2000/svg";

  function el(name, attrs) {
    var node = document.createElementNS(NS, name);
    for (var key in attrs) {
      if (Object.prototype.hasOwnProperty.call(attrs, key)) {
        node.setAttribute(key, attrs[key]);
      }
    }
    return node;
  }

  function frame(host, width, height) {
    host.innerHTML = "";
    var svg = el("svg", {
      viewBox: "0 0 " + width + " " + height,
      preserveAspectRatio: "xMidYMid meet",
      role: "img",
    });
    host.appendChild(svg);
    return svg;
  }

  function fixed(value, digits) {
    var number = Number(value);
    if (!isFinite(number)) return "—";
    return number.toFixed(typeof digits === "number" ? digits : 2);
  }

  function linearTicks(min, max, count) {
    if (min === max) return [min];
    var raw = (max - min) / count;
    var magnitude = Math.pow(10, Math.floor(Math.log10(raw)));
    var normalised = raw / magnitude;
    var step =
      (normalised < 1.5 ? 1 : normalised < 3 ? 2 : normalised < 7 ? 5 : 10) *
      magnitude;
    var start = Math.ceil(min / step) * step;
    var ticks = [];
    for (var value = start; value <= max + step * 1e-6; value += step) {
      ticks.push(Number(value.toFixed(10)));
    }
    return ticks;
  }

  function domainOf(values, padding) {
    var finite = values.filter(function (value) {
      return isFinite(value);
    });
    if (!finite.length) return [0, 1];
    var low = Math.min.apply(null, finite);
    var high = Math.max.apply(null, finite);
    if (low === high) {
      low -= 0.5;
      high += 0.5;
    }
    var span = high - low;
    var pad = typeof padding === "number" ? padding : 0.06;
    return [low - span * pad, high + span * pad];
  }

  function tooltip(node, text) {
    if (!text) return;
    var title = el("title", {});
    title.textContent = text;
    node.appendChild(title);
  }

  function axisLabels(svg, opts, width, height, margins) {
    if (opts.xLabel) {
      var x = el("text", {
        x: margins.left + (width - margins.left - margins.right) / 2,
        y: height - 6,
        "text-anchor": "middle",
        class: "axis-label",
      });
      x.textContent = opts.xLabel;
      svg.appendChild(x);
    }
    if (opts.yLabel) {
      var y = el("text", {
        x: 12,
        y: margins.top + (height - margins.top - margins.bottom) / 2,
        "text-anchor": "middle",
        class: "axis-label",
        transform:
          "rotate(-90 12 " +
          (margins.top + (height - margins.top - margins.bottom) / 2) +
          ")",
      });
      y.textContent = opts.yLabel;
      svg.appendChild(y);
    }
  }

  function scatter(host, opts) {
    var width = opts.width || Math.max(300, Math.round(host.clientWidth || 620));
    var height = opts.height || 320;
    var margins = { left: 58, right: 16, top: 14, bottom: 46 };
    var svg = frame(host, width, height);
    var points = opts.points || [];
    if (!points.length) {
      var empty = el("text", {
        x: width / 2,
        y: height / 2,
        "text-anchor": "middle",
        class: "axis-label",
      });
      empty.textContent = "no data";
      svg.appendChild(empty);
      return;
    }

    var xDomain =
      opts.xDomain || domainOf(points.map(function (p) { return p.x; }));
    var yDomain =
      opts.yDomain || domainOf(points.map(function (p) { return p.y; }));
    var plotWidth = width - margins.left - margins.right;
    var plotHeight = height - margins.top - margins.bottom;
    var sx = function (value) {
      return margins.left + ((value - xDomain[0]) / (xDomain[1] - xDomain[0])) * plotWidth;
    };
    var sy = function (value) {
      return margins.top + plotHeight - ((value - yDomain[0]) / (yDomain[1] - yDomain[0])) * plotHeight;
    };

    linearTicks(xDomain[0], xDomain[1], 5).forEach(function (tick) {
      svg.appendChild(
        el("line", {
          x1: sx(tick), x2: sx(tick),
          y1: margins.top, y2: margins.top + plotHeight,
          class: "grid-line",
        })
      );
      var label = el("text", {
        x: sx(tick), y: height - 28, "text-anchor": "middle", class: "tick-label",
      });
      label.textContent = (opts.xFormat || fixed)(tick);
      svg.appendChild(label);
    });
    linearTicks(yDomain[0], yDomain[1], 5).forEach(function (tick) {
      svg.appendChild(
        el("line", {
          x1: margins.left, x2: margins.left + plotWidth,
          y1: sy(tick), y2: sy(tick),
          class: "grid-line",
        })
      );
      var label = el("text", {
        x: margins.left - 8, y: sy(tick) + 3, "text-anchor": "end", class: "tick-label",
      });
      label.textContent = (opts.yFormat || fixed)(tick);
      svg.appendChild(label);
    });

    svg.appendChild(
      el("line", {
        x1: margins.left, x2: margins.left,
        y1: margins.top, y2: margins.top + plotHeight,
        class: "axis-line",
      })
    );
    svg.appendChild(
      el("line", {
        x1: margins.left, x2: margins.left + plotWidth,
        y1: margins.top + plotHeight, y2: margins.top + plotHeight,
        class: "axis-line",
      })
    );

    points.forEach(function (point) {
      var circle = el("circle", {
        cx: sx(point.x),
        cy: sy(point.y),
        r: point.radius || 5,
        fill: point.color || "#1f3a5f",
        class: "point",
      });
      tooltip(
        circle,
        point.label +
          "\n" +
          (opts.xLabel || "x") + ": " + (opts.xFormat || fixed)(point.x) +
          "\n" +
          (opts.yLabel || "y") + ": " + (opts.yFormat || fixed)(point.y)
      );
      svg.appendChild(circle);
    });

    axisLabels(svg, opts, width, height, margins);
  }

  function groupedBars(host, opts) {
    var rows = opts.rows || [];
    var width = opts.width || Math.max(300, Math.round(host.clientWidth || 620));
    var labelWidth = opts.labelWidth || (width < 500 ? 110 : 150);
    var rowHeight = 30;
    var margins = { left: labelWidth, right: 54, top: 10, bottom: 42 };
    var height = margins.top + margins.bottom + Math.max(rows.length, 1) * rowHeight;
    var svg = frame(host, width, height);
    if (!rows.length) {
      var empty = el("text", {
        x: width / 2, y: height / 2, "text-anchor": "middle", class: "axis-label",
      });
      empty.textContent = "no encoded layers";
      svg.appendChild(empty);
      return;
    }

    var values = [];
    rows.forEach(function (row) {
      row.values.forEach(function (value) {
        if (isFinite(value)) values.push(value);
      });
    });
    var max = Math.max.apply(null, values.concat([0.001])) * 1.08;
    var plotWidth = width - margins.left - margins.right;
    var seriesCount = rows[0].values.length;
    var barHeight = Math.min(12, (rowHeight - 8) / seriesCount);
    var colours = opts.colours || ["#1f3a5f", "#b07a4a", "#7f97ad"];

    rows.forEach(function (row, rowIndex) {
      var top = margins.top + rowIndex * rowHeight;
      var label = el("text", {
        x: margins.left - 8,
        y: top + rowHeight / 2 + 3,
        "text-anchor": "end",
        class: "tick-label",
      });
      // No <title> on <text>: browsers lay out descendant text nodes of an SVG
      // text element, so a tooltip there would be concatenated into the label.
      label.textContent = row.label.length > 22 ? row.label.slice(0, 21) + "…" : row.label;
      svg.appendChild(label);

      row.values.forEach(function (value, seriesIndex) {
        var bar = el("rect", {
          x: margins.left,
          y: top + 5 + seriesIndex * (barHeight + 2),
          width: Math.max((value / max) * plotWidth, 0),
          height: barHeight,
          fill: colours[seriesIndex % colours.length],
          rx: 2,
          class: "bar",
        });
        tooltip(
          bar,
          row.label +
            "\n" +
            (opts.series[seriesIndex] || "value") +
            ": " +
            fixed(value, 2) +
            (row.note ? "\n" + row.note : "")
        );
        svg.appendChild(bar);
        var valueLabel = el("text", {
          x: margins.left + Math.max((value / max) * plotWidth, 0) + 6,
          y: top + 5 + seriesIndex * (barHeight + 2) + barHeight - 2,
          class: "value-label",
        });
        valueLabel.textContent = fixed(value, 2);
        svg.appendChild(valueLabel);
      });
    });

    linearTicks(0, max, 4).forEach(function (tick) {
      var x = margins.left + (tick / max) * plotWidth;
      svg.appendChild(
        el("line", {
          x1: x, x2: x, y1: margins.top, y2: height - margins.bottom, class: "grid-line",
        })
      );
      var label = el("text", {
        x: x, y: height - margins.bottom + 14, "text-anchor": "middle", class: "tick-label",
      });
      label.textContent = fixed(tick, tick >= 10 ? 0 : 2);
      svg.appendChild(label);
    });

    axisLabels(
      svg,
      { xLabel: opts.xLabel, yLabel: "" },
      width,
      height,
      margins
    );
  }

  function stacked(host, opts) {
    var parts = (opts.parts || []).filter(function (part) {
      return part.value > 0;
    });
    var width = opts.width || Math.max(300, Math.round(host.clientWidth || 620));
    var height = 64;
    var margins = { left: 0, right: 0, top: 10, bottom: 10 };
    var svg = frame(host, width, height);
    var total = parts.reduce(function (sum, part) {
      return sum + part.value;
    }, 0);
    if (!total) return;

    var x = 0;
    parts.forEach(function (part) {
      var segmentWidth = (part.value / total) * width;
      var rect = el("rect", {
        x: x,
        y: margins.top,
        width: Math.max(segmentWidth, 0.5),
        height: height - margins.top - margins.bottom,
        fill: part.color,
        class: "bar",
      });
      tooltip(rect, part.label + ": " + fixed((part.value / total) * 100, 1) + "%");
      svg.appendChild(rect);
      if (segmentWidth > 46) {
        var label = el("text", {
          x: x + segmentWidth / 2,
          y: margins.top + (height - margins.top - margins.bottom) / 2 + 4,
          "text-anchor": "middle",
          fill: "#ffffff",
          "font-size": "10",
          "font-weight": "600",
        });
        label.textContent = fixed((part.value / total) * 100, 0) + "%";
        svg.appendChild(label);
      }
      x += segmentWidth;
    });
  }

  function histogram(host, opts) {
    var bins = opts.bins || [];
    var width = opts.width || Math.max(300, Math.round(host.clientWidth || 620));
    var height = opts.height || 220;
    var margins = { left: 46, right: 12, top: 12, bottom: 44 };
    var svg = frame(host, width, height);
    if (!bins.length) {
      var empty = el("text", {
        x: width / 2, y: height / 2, "text-anchor": "middle", class: "axis-label",
      });
      empty.textContent = "no codes";
      svg.appendChild(empty);
      return;
    }
    var max = Math.max.apply(null, bins.map(function (bin) { return bin.count; }).concat([1])) * 1.08;
    var plotWidth = width - margins.left - margins.right;
    var plotHeight = height - margins.top - margins.bottom;
    var slot = plotWidth / bins.length;
    var barWidth = Math.min(slot * 0.62, 54);

    bins.forEach(function (bin, index) {
      var barHeight = (bin.count / max) * plotHeight;
      var x = margins.left + slot * index + (slot - barWidth) / 2;
      var y = margins.top + plotHeight - barHeight;
      var rect = el("rect", {
        x: x, y: y, width: barWidth, height: barHeight,
        fill: opts.color || "#2f6f9f", rx: 2, class: "bar",
      });
      tooltip(rect, bin.label + ": " + bin.count + " symbol(s)");
      svg.appendChild(rect);
      var count = el("text", {
        x: x + barWidth / 2, y: y - 5, "text-anchor": "middle", class: "value-label",
      });
      count.textContent = String(bin.count);
      svg.appendChild(count);
      var label = el("text", {
        x: x + barWidth / 2, y: height - margins.bottom + 15,
        "text-anchor": "middle", class: "tick-label",
      });
      label.textContent = bin.label;
      svg.appendChild(label);
    });

    linearTicks(0, max, 3).forEach(function (tick) {
      var y = margins.top + plotHeight - (tick / max) * plotHeight;
      svg.appendChild(
        el("line", {
          x1: margins.left, x2: margins.left + plotWidth, y1: y, y2: y, class: "grid-line",
        })
      );
      var label = el("text", {
        x: margins.left - 8, y: y + 3, "text-anchor": "end", class: "tick-label",
      });
      label.textContent = fixed(tick, 0);
      svg.appendChild(label);
    });

    axisLabels(svg, { xLabel: opts.xLabel, yLabel: opts.yLabel }, width, height, margins);
  }

  window.BatCharts = {
    scatter: scatter,
    groupedBars: groupedBars,
    stacked: stacked,
    histogram: histogram,
    format: fixed,
  };
})();
