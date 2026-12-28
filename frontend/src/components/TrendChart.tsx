import { type KeyboardEvent, type PointerEvent, useId, useState } from "react";
import { formatShortDate } from "../format";

interface Point {
  date: string;
  value: number;
}

// Size of the drawing in SVG units. The browser scales it to the available width.
const WIDTH = 330;
const HEIGHT = 170;
const MARGIN = { top: 16, right: 34, bottom: 26, left: 34 };

/** A tidy top for the axis whose half is a whole number too, because we also label the middle. */
function niceMaximum(value: number): number {
  const half = Math.max(value / 2, 1);
  const step = Math.max(10 ** Math.floor(Math.log10(half)) / 2, 1);
  return 2 * Math.ceil(half / step) * step;
}

/** A small line chart in plain SVG: one series, hover or arrow keys to read exact values. */
export function TrendChart({ title, points }: { title: string; points: Point[] }) {
  const titleId = useId();
  const [active, setActive] = useState<number | null>(null);
  const last = points.length - 1;
  const lastPoint = points[last];
  if (!lastPoint) return <p className="muted">There is no data for this period.</p>;

  const maximum = niceMaximum(Math.max(...points.map((point) => point.value)));
  const x = (index: number) => MARGIN.left + (index / Math.max(last, 1)) * (WIDTH - MARGIN.left - MARGIN.right);
  const y = (value: number) => HEIGHT - MARGIN.bottom - (value / maximum) * (HEIGHT - MARGIN.top - MARGIN.bottom);
  const path = points.map((point, i) => `${i === 0 ? "M" : "L"}${x(i)},${y(point.value)}`).join(" ");
  const activePoint = active === null ? undefined : points[active];

  function handlePointerMove(event: PointerEvent<SVGSVGElement>) {
    const box = event.currentTarget.getBoundingClientRect();
    const svgX = ((event.clientX - box.left) / box.width) * WIDTH;
    const index = Math.round(((svgX - MARGIN.left) / (WIDTH - MARGIN.left - MARGIN.right)) * last);
    setActive(Math.min(Math.max(index, 0), last));
  }

  function handleKeyDown(event: KeyboardEvent) {
    const move = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
    if (move === undefined) return;
    event.preventDefault();
    setActive(Math.min(Math.max((active ?? last) + move, 0), last));
  }

  return (
    <figure className="chart">
      <figcaption id={titleId}>{title}</figcaption>
      <div className="chart-area">
        <svg
          viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
          role="img"
          aria-labelledby={titleId}
          tabIndex={0}
          onPointerMove={handlePointerMove}
          onPointerLeave={() => setActive(null)}
          onKeyDown={handleKeyDown}
          onBlur={() => setActive(null)}
        >
          {[0, maximum / 2, maximum].map((tick) => (
            <g key={tick}>
              <line className="grid" x1={MARGIN.left} x2={WIDTH - MARGIN.right} y1={y(tick)} y2={y(tick)} />
              <text className="tick" x={MARGIN.left - 6} y={y(tick) + 4} textAnchor="end">
                {tick}
              </text>
            </g>
          ))}
          <text className="tick" x={x(0)} y={HEIGHT - 6}>
            {formatShortDate(points[0]!.date)}
          </text>
          <text className="tick" x={x(last)} y={HEIGHT - 6} textAnchor="end">
            {formatShortDate(lastPoint.date)}
          </text>

          {active !== null && (
            <line className="crosshair" x1={x(active)} x2={x(active)} y1={MARGIN.top} y2={HEIGHT - MARGIN.bottom} />
          )}
          <path className="line" d={path} />
          <circle className="dot" cx={x(active ?? last)} cy={y((activePoint ?? lastPoint).value)} r={4} />
          {!activePoint && (
            <text className="value-label" x={x(last) + 9} y={y(lastPoint.value) + 4}>
              {lastPoint.value}
            </text>
          )}
        </svg>
        {active !== null && activePoint && (
          <div
            className="tooltip"
            style={{
              left: `${(x(active) / WIDTH) * 100}%`,
              // Keep the tooltip inside the chart at both ends.
              transform: `translateX(${active > last / 2 ? "calc(-100% - 10px)" : "10px"})`,
            }}
          >
            <strong>{activePoint.value}</strong> week of {formatShortDate(activePoint.date)}
          </div>
        )}
      </div>
    </figure>
  );
}
