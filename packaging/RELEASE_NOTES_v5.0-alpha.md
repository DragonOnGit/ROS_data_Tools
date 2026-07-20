# ROS Data Tools v5.0-alpha

v5.0 首个 React/Tauri 桌面 Alpha 版本。

- React + TypeScript 工作区替代 PyQt 主界面，保留一个 Alpha 周期的旧 UI 回退入口。
- Python sidecar 通过本地 FastAPI/WebSocket 提供 bag、CSV、TF、轨迹和建图服务。
- 全量点云继续在 Python 侧分块计算，浏览器只接收 LOD 预览和压缩栅格。
- Windows 提供 NSIS 安装包和 ZIP，Ubuntu 提供 AppImage、deb 和 tar.gz。
- v4 CSV 缓存、转换结果和参考轨迹 XML 格式保持兼容。
