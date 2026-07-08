"""Build llmperf wheel with timestamp build-tag in filename.

输出 `dist/llmperf-{version}-{YYYYMMDDHHMM}-py3-none-any.whl`，
时间戳精确到分钟。**PEP 491** build tag 合法，pip 能正常识别和安装；
版本号本身不变（pyproject.toml `version = "0.1.0"` 不动）。

用法:
    python build_wheel.py
"""

from __future__ import annotations

import io
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def main() -> None:
    # Windows 默认 GBK console 不识别 ✓ / → 等 unicode；强制 stdout 用 UTF-8
    if hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

    repo = Path(__file__).resolve().parent
    dist = repo / "dist"

    # 1. 跑原生 build，得到无 build-tag 的 wheel
    print("→ Building wheel via `python -m build --wheel`...")
    result = subprocess.run(
        [sys.executable, "-m", "build", "--wheel"],
        cwd=repo,
        check=False,
    )
    if result.returncode != 0:
        sys.exit(result.returncode)

    # 2. 找最新的 .whl
    wheels = sorted(
        dist.glob("llmperf-*.whl"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not wheels:
        sys.exit("✗ 没找到 dist/llmperf-*.whl，build 似乎失败了")
    src = wheels[0]

    # 3. 跳过已经带 build-tag 的（重复 build 时不再叠加）
    #    PEP 491: name-version-buildtag-pytag-abi-plat.whl
    #    buildtag 必须以数字开头；我们用 YYYYMMDDHHMM (12 位)
    parts = src.stem.split("-")
    # llmperf - 0.1.0 - [buildtag?] - pytag - abi - plat
    has_existing_tag = (
        len(parts) >= 6
        and parts[2]
        and parts[2][0].isdigit()
        and len(parts[2]) >= 8   # YYYYMMDD... 起步
    )

    # 4. 生成 YYYYMMDDHHMM build tag
    ts = datetime.now().strftime("%Y%m%d%H%M")

    if has_existing_tag:
        # 已经有 build tag，覆盖更新
        parts[2] = ts
        new_stem = "-".join(parts)
    else:
        # 插入 build tag
        name, version, *suffix = parts
        new_stem = "-".join([name, version, ts, *suffix])

    dst = src.with_name(new_stem + src.suffix)
    if dst.exists():
        dst.unlink()
    shutil.move(str(src), str(dst))

    size_kb = dst.stat().st_size / 1024
    rel = dst.relative_to(repo)
    print(f"✓ Wheel built: {rel}  ({size_kb:.1f} KB)")
    print(f"  build tag:    {ts}  (本地时间 {datetime.now().strftime('%Y-%m-%d %H:%M')})")
    print(f"  install:      pip install {rel}")


if __name__ == "__main__":
    main()
