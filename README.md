# ROS Data Tools v5.0-alpha

ROS Data Tools 是一个面向 ROS1 `.bag` 文件的数据解析、坐标转换、轨迹分析和点云建图桌面工具。v5 使用 Tauri + React/TypeScript 重写桌面工作区，Python sidecar 继续复用 v4 的 CSV缓存、TF、点云转换、参考轨迹和占据网格核心。

> `v5.0-alpha` 是架构迁移预发布版本。PyQt旧界面通过 `legacy_main.py` 保留一个Alpha周期；建议保留原始bag，并在正式任务中使用前核对CSV、坐标转换和地图结果。

## 主要功能

- 单次遍历 ROS1 bag，支持官方 `rosbag` 后端和纯 Python `rosbags` 后端。
- 所有话题按类型写入独立 CSV，使用 bag 指纹复用有效缓存。
- 位姿、速度、IMU、Path、PointCloud2 和 TF 使用规范化列；未知消息保存扁平化 JSON。
- 读取 `header.frame_id`、`/tf` 和 `/tf_static`，建立可校验的坐标关系图。
- 支持为指定点云话题设置 XYZ 平移与 Roll/Pitch/Yaw 旋转，并选择覆盖 TF 或在 TF 后追加修正。
- 转换后的点云保存为独立 CSV，原始数据始终保留。
- 位姿曲线、2D/3D 轨迹、七种滤波、八叉树、全局/局部占据栅格及轨迹叠加。
- 大点云建图使用 CSV 分块读取；八叉树使用磁盘 memmap，占据栅格使用两遍累计。
- React工作区包含数据概览、坐标转换、位姿分析、建图和日志，并使用ECharts、Canvas和Three.js绘制。
- Tauri负责本地文件对话框、sidecar生命周期和Windows/Ubuntu桌面打包。
- Python sidecar仅监听 `127.0.0.1`，每次启动生成会话token；全量点云不会传输到浏览器。

## 环境要求

- v5源码开发使用 Python 3.11、Node.js 20、pnpm和稳定版Rust工具链。
- 打包用户无需安装Python、Node或Rust运行时。
- Windows、Ubuntu、macOS；官方 `rosbag` 后端通常在配置完整 ROS1 环境的 Ubuntu/WSL 中使用。
- 建议为 CSV 缓存预留大于原始 bag 体积 2 到 5 倍的磁盘空间。PointCloud2 展开为逐点 CSV 后可能明显大于 bag。

## 下载预编译版本

从 [GitHub Releases](https://github.com/DragonOnGit/ROS_data_Tools/releases/tag/v5.0-alpha) 下载对应平台的附件：

- Windows x86_64：NSIS安装包或 `ROSDataTools-v5.0-alpha-windows-x86_64.zip`
- Ubuntu x86_64：AppImage、deb或 `ROSDataTools-v5.0-alpha-ubuntu-x86_64.tar.gz`
- 文件校验：`SHA256SUMS.txt`

Windows：解压 ZIP 后双击 `ROSDataTools.exe`。Alpha 版本尚未进行代码签名，若 SmartScreen 弹出提示，请先核对 SHA256，再选择“更多信息”并确认运行。

Ubuntu：

```bash
chmod +x ROS_Data_Tools_5.0.0-alpha.1_amd64.AppImage
./ROS_Data_Tools_5.0.0-alpha.1_amd64.AppImage
```

若 Ubuntu 提示缺少桌面系统库，可安装 Qt/GL 常用运行库：

```bash
sudo apt-get update
sudo apt-get install -y libgl1 libegl1 libxkbcommon-x11-0 libxcb-xinerama0 libwebkit2gtk-4.1-0
```

预编译包使用纯 Python `rosbags` 后端，不要求安装 ROS。需要官方 `rosbag` 后端时，请在已配置 ROS1 的 Ubuntu 环境中使用下方源码方式运行。

校验下载文件：

```powershell
# Windows PowerShell
Get-FileHash .\ROSDataTools-v5.0-alpha-windows-x86_64.zip -Algorithm SHA256
```

```bash
# Ubuntu
sha256sum -c SHA256SUMS.txt --ignore-missing
```

## 源码安装与运行

安装依赖：

```bash
python -m pip install -r requirements.txt
cd frontend
pnpm install
```

开发运行React界面：

```bash
python -m backend.app --port 43821 --token dev-token
cd frontend
VITE_API_URL=http://127.0.0.1:43821 VITE_API_TOKEN=dev-token pnpm dev
```

运行Tauri桌面开发版：

```bash
cd frontend
pnpm tauri dev
```

运行临时保留的PyQt旧界面：

```bash
python legacy_main.py
python legacy_main.py -f /path/to/data.bag
```

程序优先使用 ROS 环境提供的 `rosbag`；未检测到时使用 `rosbags`。

### 本地构建可执行文件

构建脚本先使用PyInstaller生成无Qt的Python sidecar，再由Tauri把React资源、sidecar和桌面壳打包。必须在目标操作系统执行对应脚本，Windows不能直接生成Ubuntu产物，反之亦然。

```powershell
# Windows PowerShell
.\packaging\build_v5_windows.ps1
```

```bash
# Ubuntu
bash packaging/build_v5_ubuntu.sh
```

输出位于 `frontend/src-tauri/target/release/bundle/`，同时生成便携压缩包。推送 `v5.0-alpha` 标签时，[发布工作流](.github/workflows/release-v5.yml) 会在GitHub原生Windows/Ubuntu runner运行Python与React测试、构建两个平台附件、生成 `SHA256SUMS.txt` 并创建prerelease。

### v5架构与API

Tauri启动 `ros-data-tools-backend` sidecar，读取包含随机端口和token的JSON握手，再把运行时信息交给React。API统一使用 `/api/v1`，任务通过 `/ws/events` 推送进度、完成、失败和取消事件。

- Bag导入、坐标转换和建图作为可取消后台job运行。
- 话题和位姿使用分页/限制点数JSON。
- 点云预览使用有界流式优先采样并返回Float32二进制。
- 占据网格使用gzip压缩的行优先Int8数据，React Canvas按占据黑色、空闲白色、未知灰色绘制。
- Windows注册表和Ubuntu Qt配置中的常用QSettings首次启动时迁移到JSON。
- v4 `manifest.json`、原始CSV和转换CSV保持兼容，不要求重新导入有效缓存。

## 使用流程

1. 在顶部工具栏选择缓存根目录；不设置时使用系统应用数据目录下的 `ROSDataTools/cache`。
2. 打开 `.bag` 文件。程序计算路径、大小、修改时间和存储格式版本指纹。
3. 有效缓存会直接复用；勾选“强制重建CSV”可重新导入。
4. 在左侧话题表查看消息类型、数量、参考坐标、CSV状态和转换状态。双击位姿或点云话题进入对应分析流程。
5. 在“坐标转换”页选择一个或多个 PointCloud2 话题以及目标坐标系。
6. 检查自动读取的 TF 关系；需要时添加手动规则并先执行“验证关系”。
7. 执行转换。全部时间点均可解析时才会注册转换结果；失败时保留原始 CSV 并显示诊断。
8. 在建图页选择“优先使用已转换数据”“原始CSV”或“转换CSV”，再生成八叉树或占据栅格。

局部地图的“局部轨迹坐标对齐”区域允许单独选择轨迹话题和点云话题，并配置：

- X/Y 轴翻转；
- XY 平移（米）；
- XY 平面 Yaw 旋转（度）。

程序将该变换同时用于局部地图中心、实际轨迹和轨迹方向箭头，使轨迹参考系与当前点云参考系保持一致。修改参数后重新生成局部地图即可生效。参考系标签会显示当前轨迹帧到点云帧的对应关系；如果点云已有转换 CSV，标签使用其目标帧。

占据栅格图采用固定离散颜色：占据网格为黑色（`#000000`），射线或观测判断为空闲的网格为白色（`#FFFFFF`），未知或没有数据的网格为灰色（`#808080`）。

### 建图显示控制与参考轨迹

建图页的“轨迹显示控制”提供以下独立开关：

- “显示无人机当前位置”控制全局单图、局部单图和双图中的当前位置三角标记；关闭它不会改变局部地图中心的计算。
- “显示局部网格图”只控制局部地图的可视化。关闭后局部地图仍会生成并保留在缓存中，全局图隐藏局部范围框，双图退化为全局单图；重新开启即可立即恢复已有局部图。
- “全局轨迹显示总开关”关闭时同时隐藏实际轨迹和参考轨迹。实际轨迹仍按时间滑块截断，参考轨迹始终完整显示。

参考轨迹区域提供全局时间偏移，位姿处理页另外提供逐点时间微调表。参考轨迹线始终完整显示，时间参数控制红色菱形“参考当前位置”标记和位置曲线上的时间对齐：

- 话题来源保留bag原始时间戳，使用 `t_ref = t_actual + offset` 查询参考位置。
- XML来源使用每个point的 `t` 加bag起始时刻形成绝对时间；话题和XML的每点微调量直接加到该点时间上。
- 全局正偏移表示在相同实际时刻选择更晚的参考位置；每点正微调表示该点发生得更晚。XYZ在相邻点间执行线性插值。
- 查询时间超出参考轨迹范围时不外推，隐藏参考位置标记并在状态区提示有效时间范围。

时间滑块、时间数值框和参考时间参数会实时刷新已有视图，不会重新生成占据网格。全局、局部、双网格图以及2D/3D轨迹分析均使用相同的实际/参考轨迹数据：实际轨迹为蓝色实线并按当前时间截断，参考轨迹为红色虚线并保持完整，参考当前位置为红色菱形。两条轨迹共同应用建图页的X/Y翻转、XY平移和Yaw旋转；3D视图的Z坐标保持不变。位置数据曲线可通过独立开关叠加参考X/Y/Z曲线和XML指定点，姿态时间曲线保持不变。

参考轨迹来源可选“指定话题”或“XML文件”。话题模式列出可解析的位姿/Path话题，并优先选择 `/position_exp`、名称包含 `expected` 或 `reference` 的话题。XML模式使用如下格式：

```xml
<?xml version="1.0"?>
<trajectory>
  <point t="0.0" x="0.0" y="0.0" z="1.0" qx="0.0" qy="0.0" qz="0.0" qw="1.0" />
  <point t="1.0" x="1.0" y="0.0" z="1.0" qx="0.0" qy="0.0" qz="0.0" qw="1.0" />
</trajectory>
```

XML中的 `t` 是相对于bag起始时刻的秒数，必须有限、非负且按文件顺序严格递增。位姿处理页的逐点时间表允许编辑每个点的微调量；微调后时间仍必须保持非递减。缺少 `t` 或其他属性、非有限数值、零长度四元数、错误根节点、无有效点或格式错误会使整个文件加载失败并清除旧参考轨迹。有效四元数会自动归一化。XML没有参考帧字段，因此继承当前实际轨迹话题的参考系；话题和XML参考轨迹均使用与实际轨迹相同的X/Y翻转、XY平移和Yaw旋转参数后再显示到点云坐标系。

“位姿数据处理”页可独立操作同一套参考来源：选择参考话题或XML、设置全局时间偏移、在表格中逐点编辑“微调(s)”，并重置选中点或全部微调。表格的“原始t”和“对齐t”均以bag起始时刻为零点；话题时间戳会自动转换为该相对时间。开启“在位姿数据曲线中显示参考轨迹”后，位置X/Y/Z曲线显示红色参考曲线，XML指定点显示为圆点，当前参考位置显示为菱形。

八叉树实现和 Python API 仍保留，但 v4.0 建图界面暂时隐藏八叉树参数组和结果页。

导入和转换均在后台线程执行，可使用工具栏或转换页的取消命令。临时目录只会在任务完整成功后原子替换正式缓存。

## 坐标转换规则

点从源坐标系转换到目标坐标系时使用：

```text
p_target = R * p_source + t
```

- TFMessage 中的变换按 ROS 语义解释为从 `child_frame_id` 到 `header.frame_id`。
- `/tf_static` 变换对所有时间有效。
- 动态 TF 的平移执行线性插值，旋转执行四元数 SLERP。
- 禁止在动态 TF 时间范围之外外推；任一选中点云帧缺少路径或时间覆盖时任务失败。
- 手动界面输入使用度，内部按 ROS 固定轴 Roll/Pitch/Yaw 约定转换为四元数。
- “覆盖TF”直接使用手动源到目标变换，可补充缺失关系。
- “TF后追加”先解析 TF 链，再在目标坐标系中应用手动修正。
- 坐标图出现循环或一个子坐标系存在多个父坐标系时会拒绝转换。

## CSV 缓存

每个 bag 缓存目录包含：

```text
<fingerprint>/
  manifest.json
  topics_summary.csv
  topics/
    <safe-topic-name>.csv
  transformed/
    <safe-topic-name>.csv
```

主要模式：

| 模式 | 关键列 |
| --- | --- |
| 位姿/速度 | `timestamp`, `frame_id`, `x`, `y`, `z`, `qw`, `qx`, `qy`, `qz`, `roll`, `pitch`, `yaw` |
| PointCloud2 | `timestamp`, `frame_id`, `message_index`, `point_index`, `x`, `y`, `z` 及可解析的其他 PointField |
| TF | `timestamp`, `parent_frame`, `child_frame`, `tx`, `ty`, `tz`, `qx`, `qy`, `qz`, `qw`, `is_static` |
| 其他消息 | `timestamp`, `header_timestamp`, `frame_id`, `data_json` |

未知消息的嵌套字段在 `data_json` 中使用点分名称扁平化；数组保存为 JSON，字节数据使用 Base64。`manifest.json` 记录话题到实际文件名、数据模式、消息数、CSV 行数、参考坐标及转换配置的映射。

## Python API

```python
from bag_parser import BagParser

parser = BagParser("flight.bag", cache_dir="D:/ros-cache")
topics = parser.parse_bag()                # 自动复用有效缓存
pose = parser.extract_pose_data("/odom")  # 每次从CSV读取

for chunk in parser.iter_topic_chunks("/points", chunk_size=50000):
    print(chunk[["x", "y", "z"]].shape)

for xyz in parser.iter_pointcloud_arrays("/points", variant="transformed"):
    process(xyz)
```

坐标转换：

```python
from coordinate_transform import ManualTransformRule, PointCloudTransformer, TransformGraph

graph = TransformGraph.from_store(parser.store)
rule = ManualTransformRule(
    topic="/points", source_frame="lidar", target_frame="map",
    tx=0.2, ty=0.0, tz=0.5, roll=0, pitch=0, yaw=90,
    mode="override",
)
output = PointCloudTransformer(parser.store, graph).transform_topic(
    "/points", "map", rule
)
```

### v3 API 迁移

- `BagParser.raw_data` 和 `pose_data_cache` 已移除。
- 使用 `iter_topic_chunks()` 或 `iter_pointcloud_arrays()` 处理大数据。
- `extract_pose_data()` 保持兼容，但每次都读取 CSV。
- `extract_pointcloud2_data()` 仍可用于小点云兼容场景；大点云应使用分块接口。
- `TopicInfo` 新增 `frame_ids`、`csv_path`、`csv_row_count` 和 `cache_state`。

## 支持的消息类型

- `nav_msgs/Odometry`
- `nav_msgs/Path`
- `geometry_msgs/PoseStamped`
- `geometry_msgs/PoseWithCovarianceStamped`
- `geometry_msgs/Twist` / `TwistStamped`
- `geometry_msgs/Vector3Stamped`
- `sensor_msgs/Imu`
- `sensor_msgs/PointCloud2`
- `tf2_msgs/TFMessage`

其他消息同样会写入通用 CSV，但不会自动加入位姿、滤波或建图工作流。

## 测试

```bash
python -m unittest discover -v
```

测试覆盖 CSV 原子缓存、指纹失效、分块读取、PointCloud2 字段解析、刚体变换、TF 插值与错误路径、手动规则、八叉树、占据栅格和既有 v3.4/v3.5 功能。

## 故障排查

- 未检测到 bag 后端：在 ROS1 终端中启动程序，或确认已安装 `rosbags`。
- CSV 缓存无写入权限：通过工具栏改用可写缓存目录。
- 转换提示时间覆盖缺失：检查点云 `header_timestamp` 是否位于动态 TF 样本范围内，或添加手动覆盖规则。
- 转换提示多父帧/循环：修正 bag 内 TF 数据或移除冲突关系；程序不会猜测路径。
- 转换 CSV 占用过大：清理当前缓存后仅重新处理需要的话题；原始 bag 不受影响。
- 更详细的 ROS 后端问题参见 [TROUBLESHOOTING.md](TROUBLESHOOTING.md)。

## 版本历史

### v5.0-alpha (2026-07-20)

- 新增Tauri v2 + React/TypeScript桌面工作区和FastAPI/WebSocket sidecar。
- 新增话题筛选、任务进度/取消、TF转换、ECharts位姿曲线、Three.js轨迹和Canvas占据网格界面。
- 参考轨迹支持话题/XML、全局时间偏移、逐点时间微调和参考当前位置标记。
- 点云预览改为严格有界LOD采样，全量转换和建图继续在Python侧分块执行。
- 新增QSettings到JSON迁移、sidecar token认证、NSIS/AppImage/deb及便携包构建流程。
- `legacy_main.py` 暂时保留PyQt旧界面一个Alpha周期。

### v4.0-alpha (2026-07-20)

- rosbag 单次流式解析并按话题写入可复用 CSV 缓存。
- 移除全量消息内存字典，增加分块读取和磁盘建图路径。
- 新增 `header.frame_id`、`/tf`、`/tf_static` 坐标图解析和时间插值。
- 新增点云手动平移/RPY旋转、TF覆盖/追加以及独立转换CSV。
- 统一占据栅格颜色：占据黑色、空闲白色、未知灰色。
- 局部地图支持轨迹话题/点云话题选择，以及轴翻转、XY平移和Yaw对齐参数。
- 新增缓存工具栏、话题数据表、坐标转换工作页、后台进度与取消。
- 建图页增加当前位置和局部网格显示开关；参考轨迹支持位姿话题或严格校验的 XML 文件，并与实际轨迹共用坐标对齐参数。
- XML参考轨迹改为每点显式 `t`，增加话题/XML逐点时间微调、无外推线性插值、位置曲线开关和当前位置标记，并扩展到2D/3D轨迹分析视图。
- 新增应用Logo，并应用到窗口、任务栏和关于对话框。
- 新增 Windows/Ubuntu PyInstaller 单文件包、双平台自动构建、SHA256 校验和 GitHub Alpha 预发布流程。
- 八叉树界面入口暂时隐藏，保留底层实现和测试以便后续恢复。
- README、Python API 和版本历史同步至 v4。

### v3.5.0

- 管道范围同步到位置曲线并支持参数实时预览。

### v3.4.0

- 新增管道范围可视化和原始/滤波数据显示模式。

### v3.3.0

- 新增时间到位置到局部地图索引、局部地图重构和轨迹时间过滤。

### v3.2.0

- 新增二维坐标修正、实际/期望轨迹叠加和轨迹显示控制。

### v3.1.0

- 修复占据栅格射线投射，增加多视图和位置指示。

### v3.0.0

- 重组界面并新增全局/局部占据栅格。

### v2.2.0

- 新增 PointCloud2、八叉树建图和可视化。

### v2.1.0

- 修复 Path 轨迹，增加 Twist 支持和动态话题列表。

### v2.0.0

- 新增 3D 轨迹、内嵌图表、日志和数据重置。

### v1.0.0

- 初始 ROS bag 解析、滤波、绘图和 CSV 导出版本。
