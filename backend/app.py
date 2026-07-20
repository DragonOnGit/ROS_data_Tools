"""FastAPI application for the React/Tauri desktop frontend."""

from __future__ import annotations

import asyncio
import os
import secrets
import socket
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, Header, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field

from .jobs import JobManager
from .session import ApplicationSession


class BagOpenRequest(BaseModel):
    path: str
    cache_dir: Optional[str] = None
    force_rebuild: bool = False


class ReferenceRequest(BaseModel):
    source: str = Field(pattern="^(topic|xml)$")
    topic: str = ""
    xml_path: str = ""
    offsets: Optional[List[float]] = None


class ReferenceConfigRequest(BaseModel):
    offsets: List[float]


class TransformRequest(BaseModel):
    target_frame: str
    topics: List[str]
    rules: List[Dict[str, Any]] = Field(default_factory=list)


class MapRequest(BaseModel):
    topic: str
    variant: str = "raw"
    config: Dict[str, Any] = Field(default_factory=dict)
    center: Optional[List[float]] = None


class ExportRequest(BaseModel):
    destination: str


def create_app(session: Optional[ApplicationSession] = None, token: Optional[str] = None) -> FastAPI:
    runtime_session = session or ApplicationSession()
    runtime_jobs = JobManager()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        runtime_jobs.attach_loop(asyncio.get_running_loop())
        yield
        runtime_jobs.close()

    app = FastAPI(title="ROS Data Tools API", version="5.0-alpha", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=["tauri://localhost", "http://tauri.localhost", "http://localhost:5173", "http://127.0.0.1:5173"],
                       allow_credentials=False, allow_methods=["*"], allow_headers=["*"])
    app.state.session = runtime_session
    app.state.jobs = runtime_jobs
    app.state.token = token or secrets.token_urlsafe(32)

    def authorize(value: Optional[str]) -> None:
        if value != app.state.token:
            raise HTTPException(status_code=401, detail="Invalid sidecar token")

    @app.get("/api/v1/health")
    def health() -> Dict[str, Any]:
        return {"ok": True, "protocol": 1, "version": "5.0-alpha"}

    @app.get("/api/v1/settings")
    def get_settings(x_sidecar_token: Optional[str] = Header(default=None)) -> Dict[str, Any]:
        authorize(x_sidecar_token); return dict(app.state.session.settings.data)

    @app.put("/api/v1/settings")
    def put_settings(values: Dict[str, Any], x_sidecar_token: Optional[str] = Header(default=None)) -> Dict[str, Any]:
        authorize(x_sidecar_token); return app.state.session.settings.update(values)

    @app.post("/api/v1/bags/open")
    def open_bag(request: BagOpenRequest, x_sidecar_token: Optional[str] = Header(default=None)) -> Dict[str, Any]:
        authorize(x_sidecar_token)
        job = app.state.jobs.submit("csv", lambda cancel, progress: app.state.session.open_bag(
            request.path, request.cache_dir, request.force_rebuild,
            progress=lambda stage, current, total: progress(current, total, stage),
            cancelled=cancel.is_cancelled))
        return {"job_id": job.id}

    @app.get("/api/v1/bags/current")
    def current_bag(x_sidecar_token: Optional[str] = Header(default=None)) -> Dict[str, Any]:
        authorize(x_sidecar_token); return app.state.session.current_bag()

    @app.post("/api/v1/cache/clear")
    def clear_cache(x_sidecar_token: Optional[str] = Header(default=None)) -> Dict[str, Any]:
        authorize(x_sidecar_token)
        try:
            return app.state.session.clear_cache()
        except RuntimeError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/v1/topics")
    def topics(query: str = "", page: int = 1, page_size: int = 100,
               x_sidecar_token: Optional[str] = Header(default=None)) -> Dict[str, Any]:
        authorize(x_sidecar_token); return app.state.session.topics(query, page, page_size)

    @app.get("/api/v1/pose/{topic:path}/series")
    def pose_series(topic: str, maximum: int = Query(default=5000, ge=1, le=100000),
                    x_sidecar_token: Optional[str] = Header(default=None)) -> Dict[str, Any]:
        authorize(x_sidecar_token); return app.state.session.pose(topic, maximum)

    @app.post("/api/v1/topics/{topic:path}/pose/extract")
    def extract_pose(topic: str, maximum: int = Query(default=5000, ge=1, le=100000),
                     x_sidecar_token: Optional[str] = Header(default=None)) -> Dict[str, Any]:
        authorize(x_sidecar_token); return app.state.session.pose(topic, maximum)

    @app.get("/api/v1/topics/{topic:path}/chunks")
    def topic_preview(topic: str, variant: str = "raw",
                      maximum: int = Query(default=100000, ge=1, le=500000),
                      x_sidecar_token: Optional[str] = Header(default=None)) -> Response:
        authorize(x_sidecar_token)
        try:
            values = app.state.session.pointcloud(topic, variant, maximum)
        except (RuntimeError, ValueError, KeyError, OSError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return Response(values.astype("<f4", copy=False).tobytes(order="C"),
                        media_type="application/octet-stream",
                        headers={"X-Point-Count": str(len(values)), "X-Point-Stride": "3"})

    @app.get("/api/v1/tf/graph")
    def tf_graph(x_sidecar_token: Optional[str] = Header(default=None)) -> Dict[str, Any]:
        authorize(x_sidecar_token); return app.state.session.graph()

    @app.post("/api/v1/transforms/validate")
    def validate_transform(request: TransformRequest, x_sidecar_token: Optional[str] = Header(default=None)) -> Dict[str, Any]:
        authorize(x_sidecar_token)
        try:
            return app.state.session.validate_transform(request.target_frame, request.topics, request.rules)
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/v1/transforms/run")
    def run_transform(request: TransformRequest, x_sidecar_token: Optional[str] = Header(default=None)) -> Dict[str, Any]:
        authorize(x_sidecar_token)
        job = app.state.jobs.submit("transform", lambda cancel, progress: app.state.session.transform(
            request.target_frame, request.topics, request.rules, progress,
            cancel.is_cancelled))
        return {"job_id": job.id}

    @app.post("/api/v1/reference/load")
    def load_reference(request: ReferenceRequest, x_sidecar_token: Optional[str] = Header(default=None)) -> Dict[str, Any]:
        authorize(x_sidecar_token)
        try:
            return app.state.session.load_reference(request.source, request.topic, request.xml_path, request.offsets)
        except (RuntimeError, ValueError, OSError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.put("/api/v1/reference/config")
    def reference_config(request: ReferenceConfigRequest, x_sidecar_token: Optional[str] = Header(default=None)) -> Dict[str, Any]:
        authorize(x_sidecar_token)
        try:
            return app.state.session.configure_reference(request.offsets)
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    def submit_map(request: MapRequest, local: bool) -> Dict[str, Any]:
        config = dict(request.config); config["variant"] = request.variant
        if local:
            if not request.center or len(request.center) < 2:
                raise HTTPException(status_code=422, detail="Local map center is required")
            task = lambda cancel, progress: app.state.session.build_local(
                request.topic, request.center, config, progress, cancel.is_cancelled)
        else:
            task = lambda cancel, progress: app.state.session.build_global(
                request.topic, config, progress, cancel.is_cancelled)
        job = app.state.jobs.submit("map", task)
        return {"job_id": job.id}

    @app.post("/api/v1/maps/global")
    def build_global(request: MapRequest, x_sidecar_token: Optional[str] = Header(default=None)) -> Dict[str, Any]:
        authorize(x_sidecar_token); return submit_map(request, False)

    @app.post("/api/v1/maps/local")
    def build_local(request: MapRequest, x_sidecar_token: Optional[str] = Header(default=None)) -> Dict[str, Any]:
        authorize(x_sidecar_token); return submit_map(request, True)

    @app.get("/api/v1/maps/{map_id}/metadata")
    def map_metadata(map_id: str, x_sidecar_token: Optional[str] = Header(default=None)) -> Dict[str, Any]:
        authorize(x_sidecar_token)
        try:
            return app.state.session.map_metadata(map_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/v1/maps/{map_id}/grid")
    def map_grid(map_id: str, x_sidecar_token: Optional[str] = Header(default=None)) -> Response:
        authorize(x_sidecar_token)
        try:
            return Response(app.state.session.map_grid(map_id), media_type="application/octet-stream",
                            headers={"Content-Encoding": "gzip"})
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/v1/jobs")
    def jobs(x_sidecar_token: Optional[str] = Header(default=None)) -> List[Dict[str, Any]]:
        authorize(x_sidecar_token); return app.state.jobs.snapshot()

    @app.get("/api/v1/logs")
    def logs(limit: int = Query(default=500, ge=1, le=2000),
             x_sidecar_token: Optional[str] = Header(default=None)) -> Dict[str, Any]:
        authorize(x_sidecar_token)
        values = app.state.session.logs[-limit:]
        return {"items": values, "total": len(app.state.session.logs)}

    @app.post("/api/v1/exports")
    def export(request: ExportRequest, x_sidecar_token: Optional[str] = Header(default=None)) -> Dict[str, Any]:
        authorize(x_sidecar_token)
        try:
            return app.state.session.export(request.destination)
        except (RuntimeError, OSError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/v1/jobs/{job_id}")
    def job(job_id: str, x_sidecar_token: Optional[str] = Header(default=None)) -> Dict[str, Any]:
        authorize(x_sidecar_token)
        value = app.state.jobs.get(job_id)
        if not value:
            raise HTTPException(status_code=404, detail="Unknown job")
        return value.event()

    @app.delete("/api/v1/jobs/{job_id}")
    def cancel_job(job_id: str, x_sidecar_token: Optional[str] = Header(default=None)) -> Dict[str, Any]:
        authorize(x_sidecar_token)
        if not app.state.jobs.cancel(job_id):
            raise HTTPException(status_code=404, detail="Unknown job")
        return {"job_id": job_id, "cancelled": True}

    @app.websocket("/ws/events")
    async def events(websocket: WebSocket, token: str = "") -> None:
        if token != app.state.token:
            await websocket.close(code=4401); return
        await websocket.accept()
        queue = app.state.jobs.subscribe()
        try:
            while True:
                await websocket.send_json(await queue.get())
        except WebSocketDisconnect:
            pass
        finally:
            app.state.jobs.unsubscribe(queue)

    return app


def main() -> None:
    import argparse
    import json
    import sys
    import uvicorn

    cli = argparse.ArgumentParser(description="ROS Data Tools headless sidecar")
    cli.add_argument("--port", type=int, default=int(os.environ.get("ROS_TOOLS_PORT", "0")))
    cli.add_argument("--token", default=os.environ.get("ROS_TOOLS_TOKEN", ""))
    args = cli.parse_args()
    requested_port = args.port
    token = args.token or secrets.token_urlsafe(32)
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", requested_port))
    listener.listen(2048)
    port = int(listener.getsockname()[1])
    print(json.dumps({"port": port, "token": token, "protocol": 1}), flush=True)
    config = uvicorn.Config(create_app(token=token), host="127.0.0.1", port=port,
                            log_level="warning")
    asyncio.run(uvicorn.Server(config).serve(sockets=[listener]))


if __name__ == "__main__":
    main()
