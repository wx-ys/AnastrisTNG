"""Generate the instructions stored alongside the API cache."""

from pathlib import Path


def cache_readme(directory, run, snap, local, *, id_finder):
    """Render an offline example for the reader that populated this cache."""
    mirror = f"local_dir={str(Path(local).resolve())!r}, " if local else ""
    options = f"{run!r}, {snap}, cache_dir=cache_dir, {mirror}offline=True"
    if id_finder:
        example = f"""finder = IDFinder.from_api({options})
print("Snapshot", finder.snapNum, finder.basePath)
# tracers = finder.find_tracers(star_ids)"""
    else:
        example = f"""snap = Snapshot.from_api({options})
print(snap.properties["run"], "snapshot", snap.snapshot, "z =", snap.properties["z"])
# sub = snap.load_particle(subhalo_id)
# mass = snap.read_particle_field(subhalo_id, "star", "mass")"""

    return f"""# AnastrisTNG API cache · 本地缓存

AnastrisTNG 在这里保存按需下载的数据，供后续查询复用。每个快照可能只缓存了部分字段或对象。

AnastrisTNG reuses downloaded data here. Each snapshot may contain only some objects or fields.

## Read offline · 离线读取

安装 [AnastrisTNG](https://github.com/wx-ys/AnastrisTNG) 后可直接运行下面的示例，离线打开 `{run}/snap_{snap:03d}`。
如需运行注释行，请填入自己的 ID，并确认相关字段已缓存。

Run the example below without an API key. The commented lines require your own IDs and cached fields.

```python
from pathlib import Path
from AnastrisTNG import {"IDFinder" if id_finder else "Snapshot"}

cache_dir = Path({str(directory.resolve())!r})
{example}
```

用下面的命令查看其他快照，再按目录名修改示例中的模拟名称和快照号。

List other snapshot folders and use their names to change the run and snapshot number above.

```python
for folder in sorted(cache_dir.glob("*/snap_*")):
    print(folder.relative_to(cache_dir))
```

## Directory layout · 目录结构

| Path | Contents · 用途 |
| --- | --- |
| `<run>/simulation.json`, `<run>/hdf5-blocks/` | Shared simulation metadata and HDF5 blocks · 模拟参数和跨快照共享的数据块 |
| `<run>/snap_NNN/header.json` | Snapshot metadata for `Snapshot.from_api` · 快照基本信息 |
| `…/snap_NNN/objects.sqlite3`, `…/snap_NNN/groupcat/` | Halo and subhalo properties and offsets · 星表和粒子偏移量 |
| `…/snap_NNN/particle-rows.sqlite3` | Particle fields cached by row · 按行缓存的粒子字段 |
| `…/snap_NNN/particles/` | Snapshot blocks for `IDFinder.from_api` · 按 ID 查询用的快照分块 |
| `.locks/` | Coordinates concurrent writes · 协调多个进程写入缓存 |

## Missing data and moving the cache · 缺失数据与迁移

离线缺少数据时会报错。如需补全，请设置环境变量 `TNG_API_KEY`，改用 `offline=False` 并重新执行查询。
迁移时请复制整个目录，将 `cache_dir` 指向本文件所在的新目录。若使用本地 HDF5 镜像，`local_dir` 仍应指向镜像的 output 目录。

If data are missing, `offline=True` raises an error. Set `TNG_API_KEY` and use `offline=False` to fetch them.
When moving the cache, copy the whole directory and set `cache_dir` to the new folder containing this file.
Keep any original HDF5 mirror available via `local_dir`.
"""
