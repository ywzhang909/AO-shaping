# 2026-12-24 RayCi 相机接入调研与适配层落地

## 背景

调研 CINOGY RayCi（光束质量分析软件）关联的相机系列与官方相机 SDK，判断能否接入 AO-shaping 仓库的 `drivers/ccd/`，并据此落地离线可用的驱动封装与测试。本记录仅记过程与决策依据，不作工程约定结论。

## 官方来源与可获取性

- 官方下载页：`https://cinogy.com/html/downloads___.html`，仅提供 RayCi Demo V2.7.18（175 MB，Windows 10/11）HiDrive 链接 `https://my.hidrive.com/lnk/PrucZgHZK`，免登录。
- Demo 包内含 `RayCi_SDK_{Python,C,Documentation,Excel,Java,LabVIEW,NET}.msi`、`RayCi_SDK_XmlRpc++.msi`；本机用 `msiexec /a <msi> /qn TARGETDIR=<dir>` 解包。
- `RayCi_SDK_Python.msi` 只含示例 `Python\Examples\example01.py`；`RayCi_SDK_Documentation.msi` 含 `XML-RPC Guide.pdf`（120 页）、`RayCiDemo_XmlRpc.xlsx`（3281 行方法表）、`RayCiDemo_XmlRpc.chm`。
- 版本口径（`https://cinogy.com/Version_Overview_RayCi.pdf`）：XML-RPC / C / .NET 封装在 Lite / Standard / Professional 的差异表，`XML-RPC Guide.pdf` 脚注明示 "The Xml-Rpc interface is not available in Lite edition"；第三方商店口径为 "RayCi-Standard (Includes SDK)"。

## 许可边界与决策

- `XML-RPC Guide.pdf` 首页写明："This main user guide must not be copied or transferred to any third party without explicit approval of CINOGY Technologies. Copyright © CINOGY Technologies GmbH 2008-2019"。
- SDK 随付费 RayCi Standard / Professional 捆绑分发，Demo 仅评估用；`General_Conditions.pdf` 为德语销售/供货/付款条款，未含软件许可授权。
- 结论：**厂商 SDK 二进制与文档不入库**，不下载来源不明的二进制，不伪造 SDK。改为自研纯标准库（`xmlrpc.client`）的协议适配层，对接 RayCi 运行中软件的 XML-RPC 服务，不冒充官方 SDK。

## 协议要点（源自官方示例与方法表）

- RayCi 启动时开启 XML-RPC，默认 `http://localhost:8080/`；`proxy = xmlrpc.client.ServerProxy(url)`，根入口 `proxy.RayCi`。
- 枚举/打开：`RayCi.LiveMode.list()`（项含 `nIdDoc` / `sName`）、`RayCi.LiveMode.Camera.getIdCamListSize(nIdDoc=-1)`、`getIdCamListItem(nIdDoc=-1, nIdCamListItem)`、`getIdCurrentCam(nIdDoc)`、`RayCi.LiveMode.open(nIdCamHigh, nIdCamLow)` → `nIdDoc`、`RayCi.LiveMode.close(nIdDoc, bWaitWhileClosing)`。
- 曝光（单位 ms）：`ExposureTime.{isAvailable,getMinimum,getMaximum,getExposureTime,isAutomatic,setAutomatic,setExposureTime}`。
- 图像：`Data.{getSizeX,getSizeY,getPreview,getPreviewRect}`，返回 `binary array of unsigned byte`（8-bit 预览，非相机原始高位深数据）。
- 错误：XML-RPC fault（含 `nErrorCode` 等 struct）；传输层错误走 `OSError`。

## 相机系列

Cinogy CinCam CMOS / CCD / InGaAs（如 CinCam CMOS-1201/1202，USB 2.0，12 bit，200 µs–200 ms）。第三方项目 `UCBoulder/cameras-beam-profilers` 的 `cinogy_uc480` 表明部分 CinCam CMOS 内置 IDS uEye（USB `VID_1409 PID_1545`），可由 `uc480_64.dll` / `ueye_api_64.dll` 经 ctypes 直接采帧，与 RayCi XML-RPC 是两条独立路径。

## 落地内容

- 新增 `src/ao_shaping/drivers/ccd/rayci/`：`driver.py`（`RayCiCamera` / `RayCiCameraError`）与包入口。仅标准库 + numpy + loguru，不加载厂商二进制。
- 注册进 `CAMERA_TYPES`（`rayci`），并在 `drivers/ccd/__init__.py`、`drivers/__init__.py` 的惰性映射里加 `RayCiCamera` / `RayCiCameraError`；**未改动 `CAMERA_TYPE_CHOICES`**，避免动 Click 静态选项与 `--help` golden，CLI 侧须经 `create_camera("rayci", ...)` 使用。
- 适配层行为：枚举/复用或新建 LiveMode/关闭、曝光范围回读与钳制、写曝光后回读校验、软件 ROI（不改传感器 AOI）、`skip_first` 与多帧平均（标注 8-bit 满量程）、故障归一化为 `RayCiCameraError`。
- 新增离线测试 `tests/ao_shaping/drivers/ccd/test_rayci_camera.py`：假 XML-RPC 传输，覆盖枚举、开闭、复用 LiveMode 不关闭、保留配置不写曝光、曝光钳制/回读失配、帧数与字节校验、ROI、错误路径；`CAMERA_TYPES` 冻结断言同步更新。

## 验证

- `.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests/ao_shaping/drivers/ccd/test_rayci_camera.py tests/ao_shaping/drivers/ccd/test_lazy_backend_imports.py tests/ao_shaping/drivers/ccd/test_camera_registry.py` → `33 passed in 13.43s`。
- `.venv\Scripts\ruff.exe check ...` → `All checks passed!`（退出码 0）。
- `.venv\Scripts\ruff.exe format --check <本次新增文件>` → `4 files already formatted`（退出码 0）。`drivers/__init__.py`、`ccd/__init__.py`、`ccd/common.py` 存在**改动前既有**的格式差异（空行/签名换行），未一并重排，避免牵动并行车道。

## 残留事项

- 无真机、无 RayCi 服务在线，适配层未做在线验证；`reset_window` 是软件 ROI，未验证传感器 AOI 与采集帧率关系。
- 若用户后续获得付费 RayCi Standard/Professional，可在 `rayci/` 内按同层契约补充真机验证，不必引入厂商 SDK 入库。
