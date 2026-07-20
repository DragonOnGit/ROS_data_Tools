import { Canvas, useFrame, useThree } from "@react-three/fiber";
import * as echarts from "echarts";
import { useEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import type { GridMetadata, PoseSeries, ReferenceSeries } from "./types";
import { api } from "./api";

export function PoseChart({ actual, reference, referenceCurrent }: { actual?: PoseSeries; reference?: PoseSeries; referenceCurrent?: { t: number; xyz: number[] } }) {
  const host = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!host.current || !actual) return;
    const chart = echarts.init(host.current);
    const series = ["x", "y", "z"].flatMap((axis, index) => {
      const key = axis as "x" | "y" | "z";
      const color = ["#1677ff", "#0f9d75", "#8b5cf6"][index];
      const values = [{ name: axis.toUpperCase(), data: actual[key].map((v, i) => [actual.timestamp[i], v]), color, dashed: false }];
      if (reference) values.push({ name: `参考${axis.toUpperCase()}`, data: reference[key].map((v, i) => [reference.timestamp[i], v]), color: "#dc3f45", dashed: true });
      return values;
    });
    chart.setOption({
      animation: false,
      tooltip: { trigger: "axis" },
      legend: { top: 4 },
      grid: { left: 56, right: 24, top: 46, bottom: 44 },
      xAxis: { type: "value", name: "t (s)", nameLocation: "middle", nameGap: 30 },
      yAxis: { type: "value", name: "m" },
      dataZoom: [{ type: "inside" }, { type: "slider", height: 18, bottom: 4 }],
      series: [...series.map((item) => ({ name: item.name, type: "line", showSymbol: false,
        data: item.data, lineStyle: { color: item.color, type: item.dashed ? "dashed" : "solid", width: 2 } })),
        ...(referenceCurrent ? referenceCurrent.xyz.map((value, index) => ({
          name: index === 0 ? "参考当前位置" : "", type: "scatter", symbol: "diamond", symbolSize: 11,
          data: [[referenceCurrent.t, value]], itemStyle: { color: "#dc3f45" },
        })) : [])],
    });
    const resize = () => chart.resize(); window.addEventListener("resize", resize);
    return () => { window.removeEventListener("resize", resize); chart.dispose(); };
  }, [actual, reference, referenceCurrent]);
  return <div className="chart-host" ref={host} aria-label="位姿时间曲线" />;
}

function Controls() {
  const { camera, gl } = useThree();
  const controls = useMemo(() => new OrbitControls(camera, gl.domElement), [camera, gl]);
  useFrame(() => controls.update());
  useEffect(() => () => controls.dispose(), [controls]);
  return null;
}

function TrajectoryLine({ data, color }: { data: PoseSeries; color: string }) {
  const line = useMemo(() => {
    const points = data.x.map((x, index) => new THREE.Vector3(x, data.y[index], data.z[index]));
    const geometry = new THREE.BufferGeometry().setFromPoints(points);
    return new THREE.Line(geometry, new THREE.LineBasicMaterial({ color }));
  }, [data, color]);
  useEffect(() => () => { line.geometry.dispose(); (line.material as THREE.Material).dispose(); }, [line]);
  return <primitive object={line} />;
}

export function Trajectory3D({ actual, reference, referenceCurrent }: { actual?: PoseSeries; reference?: PoseSeries; referenceCurrent?: number[] }) {
  return <div className="three-host"><Canvas camera={{ position: [6, 6, 6], fov: 50 }}>
    <color attach="background" args={["#f7f9fc"]} />
    <gridHelper args={[20, 20, "#a9b2c3", "#d8dee8"]} />
    <axesHelper args={[2]} />
    {actual && <TrajectoryLine data={actual} color="#1677ff" />}
    {reference && <TrajectoryLine data={reference} color="#dc3f45" />}
    {referenceCurrent && <mesh position={referenceCurrent as [number, number, number]}><octahedronGeometry args={[0.14]} /><meshBasicMaterial color="#dc3f45" /></mesh>}
    <Controls />
  </Canvas></div>;
}

export type GridOverlay = {
  actual?: PoseSeries;
  reference?: ReferenceSeries;
  referenceCurrent?: number[];
  showActual?: boolean;
  showReference?: boolean;
  showCurrentPosition?: boolean;
};

function drawGridOverlay(
  context: CanvasRenderingContext2D,
  metadata: GridMetadata,
  overlay: GridOverlay,
) {
  const { width, height, origin, resolution } = metadata;
  const toCanvas = (x: number, y: number): [number, number] => [
    (x - origin[0]) / resolution,
    height - (y - origin[1]) / resolution,
  ];
  const drawPath = (xs: number[], ys: number[], color: string) => {
    if (xs.length < 2) return;
    context.beginPath();
    xs.forEach((x, index) => {
      const [px, py] = toCanvas(x, ys[index]);
      if (index === 0) context.moveTo(px, py); else context.lineTo(px, py);
    });
    context.strokeStyle = color;
    context.lineWidth = Math.max(1.5, Math.min(3, width / 350));
    context.setLineDash(color === "#dc3f45" ? [6, 4] : []);
    context.stroke();
    context.setLineDash([]);
  };
  if (overlay.showActual !== false && overlay.actual) {
    drawPath(overlay.actual.x, overlay.actual.y, "#1677ff");
  }
  if (overlay.showReference !== false && overlay.reference) {
    drawPath(overlay.reference.x, overlay.reference.y, "#dc3f45");
  }
  if (overlay.showCurrentPosition !== false && overlay.actual && overlay.actual.x.length) {
    const last = overlay.actual.x.length - 1;
    const [px, py] = toCanvas(overlay.actual.x[last], overlay.actual.y[last]);
    context.beginPath();
    context.moveTo(px, py - 7); context.lineTo(px - 6, py + 5); context.lineTo(px + 6, py + 5);
    context.closePath(); context.fillStyle = "#1677ff"; context.fill();
    context.strokeStyle = "#ffffff"; context.lineWidth = 1; context.stroke();
  }
  const referenceCurrent = overlay.referenceCurrent;
  if (overlay.showReference !== false && referenceCurrent && referenceCurrent.length >= 2) {
    const [px, py] = toCanvas(referenceCurrent[0], referenceCurrent[1]);
    context.beginPath(); context.moveTo(px, py - 7); context.lineTo(px + 7, py); context.lineTo(px, py + 7);
    context.lineTo(px - 7, py); context.closePath(); context.fillStyle = "#dc3f45"; context.fill();
    context.strokeStyle = "#ffffff"; context.lineWidth = 1; context.stroke();
  }
}

export function GridCanvas({ metadata, overlay = {} }: { metadata: GridMetadata; overlay?: GridOverlay }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    let cancelled = false;
    void api.mapGrid(metadata.map_id).then((buffer) => {
      if (cancelled || !canvas.current) return;
      const values = new Int8Array(buffer);
      const image = new ImageData(metadata.width, metadata.height);
      for (let i = 0; i < values.length; i += 1) {
        const shade = values[i] === metadata.occupied_value ? 0 : values[i] === metadata.free_value ? 255 : 128;
        const offset = i * 4;
        image.data[offset] = shade; image.data[offset + 1] = shade; image.data[offset + 2] = shade; image.data[offset + 3] = 255;
      }
      const target = canvas.current; target.width = metadata.width; target.height = metadata.height;
      const context = target.getContext("2d");
      if (!context) return;
      context.putImageData(image, 0, 0);
      drawGridOverlay(context, metadata, overlay);
    });
    return () => { cancelled = true; };
  }, [metadata, overlay]);
  return <div className="grid-viewport"><canvas ref={canvas} aria-label="占据网格图" /></div>;
}
