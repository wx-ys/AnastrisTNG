# AnastrisTNG

[English](README.md) · 简体中文 · [架构与开发指南](architecture/README.md)

用 **[pynbody](https://github.com/pynbody/pynbody)** 分析 **Illustris**、**IllustrisTNG** 和 **TNG-Cluster** 的粒子、星表和 SubLink 并合树。

## 安装

使用 Python 3.8 或更高版本。

```shell
git clone https://github.com/wx-ys/AnastrisTNG.git
cd AnastrisTNG
python -m pip install -e .
```

## 读取第一个 subhalo

可以从本地快照读取数据，也可以通过 TNG 公共 API 按需获取数据。两种方式共用同一套分析代码。

下面通过 API 读取 TNG50-1 的 12 号 subhalo，并计算它的原子氢总质量。[获取 TNG API 密钥](https://www.tng-project.org/users/profile/)。

```python
from AnastrisTNG import Snapshot

snap = Snapshot.from_api("TNG50-1", 99, api_key="YOUR_API_KEY")
sub = snap.load_particle(12)
sub.physical_units()

spin = sub.GC["SubhaloSpin"]
print(sub.gas["mHI"].sum())
```

[查看完整 API 示例](examples/AnastrisTNG_api_usage.ipynb)。

默认情况下，`load_particle` 先读取粒子数。首次访问 `sub.s["pos"]` 时，如果本地没有恒星坐标，才向 TNG 请求这一个字段。`Waiting for cutout headers` 表示还在等下载响应头。收到文件大小后才能计算百分比。结束时，`cutout headers` 和 `download` 分别记录等待响应头和接收正文的累计时间。Notebook 中的 `avg` 按整个读取过程计算，包含等待和缓存读写。

如果标题还含有 `offsets via Range`，程序也在远程读取粒子偏移表。这一步可以和下载重叠，也可能更晚完成。偏移表和粒子行写入缓存后，重新打开同一缓存就能离线读取这些坐标。

如果还要用恒星速度和质量，在 `load_particle` 前指定这三个字段，合并成一次请求，省去逐个字段等待响应的时间。只需要坐标时保留默认设置即可。

```python
snap.load_particle_para["star_fields"] = ["Coordinates", "Velocities", "Masses"]
sub = snap.load_particle(10)
sub.physical_units()
pos, vel, mass = sub.s["pos"], sub.s["vel"], sub.s["mass"]
```

如果已有本地数据，只需换一行打开快照。

```python
snap = Snapshot("/data/TNG50-1/output", 99)
```

## 复用 API 缓存

`Snapshot.from_api` 和 `IDFinder.from_api` 默认共用 `~/.cache/AnastrisTNG/`。也可以传入 `cache_dir` 自定义位置，路径应指向包含各个模拟目录的缓存根目录。

打开根目录下的 `README.md`，即可复制带有实际路径、模拟名称和快照号的离线读取示例。以 `offline=False` 使用缓存时，AnastrisTNG 会自动补齐缺少的说明文件，保留已有的同名文件。`offline=True` 时只能读取已缓存的数据和 `local_dir` 指定的本地镜像。

## 按 ID 查找粒子

设置 `TNG_API_KEY`，将恒星粒子的 ID 作为 `star_ids` 传入。首次查询会顺序扫描快照分块，并将读取的 ID 列缓存在磁盘上。换一批 ID 不必重新下载这些列。离线查询如果缺少必需的数据，会报错而不是返回空结果。

```python
from AnastrisTNG.TNGtools import IDFinder

finder = IDFinder.from_api("TNG50-1", 99)
tracers = finder.find_tracers(star_ids)

offline = IDFinder.from_api("TNG50-1", 99, offline=True)
parents = offline.find_tracers(tracers["TracerID"], istracerid=True)
```

## 分析示例

| [径向剖面](examples/AnastrisTNG_profile-cn.ipynb) | [垂向剖面](examples/AnastrisTNG_profile-cn.ipynb) |
| :---: | :---: |
| ![径向剖面](images/radial_profile.png) | ![垂向剖面](images/vertical_profile.png) |

**[用 GalaxyPose 分析恒星形成史](examples/AnastrisTNG_galpos_SFH-cn.ipynb)**

[![恒星形成率的演化](https://raw.githubusercontent.com/GalaxySimAnalytics/GalaxyPose/main/examples/sfr_evolution.png)](https://github.com/GalaxySimAnalytics/GalaxyPose/blob/main/examples/sfr_evolution.png)

### 示例 Notebook

| 想做什么 | Notebook |
| --- | --- |
| 加载 halo、subhalo 或 TNG-Cluster 的 zoom 区域 | [快速上手](examples/AnastrisTNG_quick_start-cn.ipynb) |
| 计算星系属性，调整星系视角 | [星系属性](examples/AnastrisTNG_galaxy_func-cn.ipynb) · [星系正面投影](examples/AnastrisTNG_galaxy_face_on-cn.ipynb) |
| 测量径向和垂向剖面 | [剖面分析](examples/AnastrisTNG_profile-cn.ipynb) |
| 追踪并合历史或跨快照追踪粒子 | [并合树](examples/AnastrisTNG_evolution_history-cn.ipynb) · [粒子追踪](examples/AnastrisTNG_trace_particles.ipynb) |
| 使用扩展分析工具 | [GalaxyPose 恒星形成历史](examples/AnastrisTNG_galpos_SFH-cn.ipynb) · [pynbody-extras](examples/AnastrisTNG_pynext_example-cn.ipynb) |

---

由 [Shuai Lu](https://github.com/wx-ys) 维护，采用 [MIT 许可证](LICENSE)。本项目基于 [pynbody](https://github.com/pynbody/pynbody)、[illustris_python](https://github.com/illustristng/illustris_python) 和 [pytreegrav](https://github.com/mikegrudic/pytreegrav)。
