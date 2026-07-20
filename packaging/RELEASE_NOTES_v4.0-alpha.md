# ROS Data Tools v4.0-alpha

首个 v4.0 alpha 预发布版本，提供 Windows x86_64 和 Ubuntu x86_64 独立运行包。

## 下载与运行

- Windows：解压 `ROSDataTools-v4.0-alpha-windows-x86_64.zip` 后运行 `ROSDataTools.exe`。
- Ubuntu：解压 `ROSDataTools-v4.0-alpha-ubuntu-x86_64.tar.gz`，执行 `chmod +x ROSDataTools` 后运行 `./ROSDataTools`。
- `SHA256SUMS.txt` 可用于校验下载完整性。

独立包默认使用纯 Python `rosbags` 读取 ROS1 bag，不要求安装 ROS。需要官方 `rosbag` 后端时，请在 ROS1 Ubuntu 环境中按源码方式安装并运行。

## 主要能力

- 按话题 CSV 缓存、分块读取和点云坐标转换。
- 全局/局部占据网格、轨迹和参考轨迹 XML 显示。
- PyQt5 桌面界面和应用 Logo。

这是 alpha 版本，建议保留原始 bag 并在正式使用前核对生成的 CSV 和地图结果。
