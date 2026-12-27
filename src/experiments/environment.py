"""Chuẩn bị môi trường chạy thí nghiệm trên Kaggle (2x T4) — dùng trong các notebook.

- `require_gpu`: dừng ngay nếu không có GPU CUDA (dự án KHÔNG chạy model trên CPU).
- `gpu_report`: tên + VRAM từng GPU.
- `assign_devices`: Kaggle 2xT4 -> MLLM ở cuda:0, SAM + EasyOCR ở cuda:1; 1 GPU -> dùng chung cuda:0.
- `install_ocr_packages`: cài tesseract-ocr (+ gói tiếng Việt) bằng apt-get (chỉ trên Kaggle/Linux).
- `ensure_sam_weights`: tìm trọng số SAM trong /kaggle/input, nếu không có thì tải về weights/.
- `load_kaggle_secrets`: nạp API key / HF_TOKEN từ Kaggle Secrets vào biến môi trường.
- `environment_snapshot`: phiên bản thư viện, GPU, commit code (đọc .git/HEAD, KHÔNG gọi lệnh git).

Usage (cell đầu notebook trên Kaggle):
    from src.experiments.environment import require_gpu, assign_devices, install_ocr_packages, ensure_sam_weights
    require_gpu()
    install_ocr_packages(lang="en")
    cfg = assign_devices(cfg, model_key="qwen25_vl_7b_local")
    ensure_sam_weights(cfg)
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any

from src.config import PROJECT_ROOT, deep_update, resolve_path
from src.tools.models_loader import SAM_CHECKPOINT_URLS


def is_kaggle() -> bool:
    """Đang chạy trên Kaggle không.

    Returns:
        True nếu có biến KAGGLE_KERNEL_RUN_TYPE hoặc thư mục /kaggle/working.
    """
    return bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE")) or Path("/kaggle/working").exists()


def gpu_report() -> list[dict[str, Any]]:
    """Liệt kê GPU CUDA.

    Returns:
        Danh sách {index, name, total_gb, free_gb}.
    """
    try:
        import torch
    except ImportError:
        return []
    if not torch.cuda.is_available():
        return []
    out = []
    for i in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(i)
        out.append({"index": i, "name": torch.cuda.get_device_name(i), "total_gb": round(total / 2**30, 2), "free_gb": round(free / 2**30, 2)})
    return out


def require_gpu(min_gpus: int = 1) -> list[dict[str, Any]]:
    """Đảm bảo có GPU; dừng nếu không (không bao giờ chạy model trên CPU).

    Args:
        min_gpus: Số GPU tối thiểu.

    Returns:
        Báo cáo GPU.

    Raises:
        RuntimeError: Không đủ GPU.
    """
    gpus = gpu_report()
    if len(gpus) < min_gpus:
        raise RuntimeError(
            f"Cần ít nhất {min_gpus} GPU CUDA nhưng tìm thấy {len(gpus)}. "
            "Trên Kaggle: Settings > Accelerator > GPU T4 x2. Dự án không chạy model trên CPU."
        )
    return gpus


def assign_devices(cfg: dict[str, Any], model_key: str | None = None) -> dict[str, Any]:
    """Phân GPU cho MLLM và tool thị giác.

    Args:
        cfg: Cấu hình.
        model_key: Preset MLLM sẽ dùng (để đặt device của preset).

    Returns:
        Cấu hình mới với `tools.device` và `models.<key>.device` đã đặt.
    """
    n = len(gpu_report())
    updates: dict[str, Any] = {"tools": {"device": "cuda:1" if n >= 2 else "cuda:0"}}
    if model_key and model_key in cfg.get("models", {}):
        dev = cfg["models"][model_key].get("device", "cuda:0")
        if dev not in ("auto", "balanced"):     # model chia nhiều GPU thì giữ nguyên
            updates["models"] = {model_key: {"device": "cuda:0"}}
    return deep_update(cfg, updates)


def _run(cmd: list[str]) -> int:
    """Chạy lệnh hệ thống, in lỗi ngắn nếu thất bại.

    Args:
        cmd: Lệnh.

    Returns:
        Mã thoát.
    """
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"[env] Lệnh thất bại ({res.returncode}): {' '.join(cmd)}\n{res.stderr[-800:]}")
    return res.returncode


def install_ocr_packages(lang: str = "en") -> bool:
    """Cài Tesseract (và gói tiếng Việt khi lang="vi") trên Kaggle/Linux nếu chưa có.

    Args:
        lang: Ngôn ngữ dữ liệu.

    Returns:
        True nếu tesseract khả dụng sau khi cài.
    """
    need_vie = lang == "vi"
    have = shutil.which("tesseract") is not None
    if have and need_vie:
        res = subprocess.run(["tesseract", "--list-langs"], capture_output=True, text=True)
        have = "vie" in (res.stdout + res.stderr)
    if have:
        return True
    if platform.system() != "Linux":
        print("[env] Không tự cài tesseract ngoài Linux; EasyOCR sẽ được dùng làm OCR dự phòng.")
        return False
    pkgs = ["tesseract-ocr"] + (["tesseract-ocr-vie"] if need_vie else [])
    _run(["apt-get", "-qq", "update"])
    _run(["apt-get", "-qq", "install", "-y", *pkgs])
    return shutil.which("tesseract") is not None


def ensure_sam_weights(cfg: dict[str, Any], search_root: str | Path = "/kaggle/input", download: bool = True) -> Path | None:
    """Đảm bảo có trọng số SAM tại `paths.sam_checkpoint`.

    Thứ tự: file đã có -> tìm `sam_<type>*.pth` trong /kaggle/input (dataset trọng số do người dùng thêm)
    -> tải từ fbaipublicfiles (vit_h ~2.4GB, vit_b ~375MB).

    Args:
        cfg: Cấu hình (paths.sam_checkpoint, tools.sam_model_type, tools.segmentation_backend).
        search_root: Thư mục tìm trọng số có sẵn.
        download: Cho phép tải về.

    Returns:
        Đường dẫn trọng số hoặc None (khi segmentation_backend = color hoặc tải thất bại).
    """
    tools = cfg.get("tools", {})
    if str(tools.get("segmentation_backend", "sam")).lower() != "sam":
        print("[env] segmentation_backend != sam -> bỏ qua trọng số SAM.")
        return None
    model_type = tools.get("sam_model_type", "vit_h")
    target = resolve_path(cfg.get("paths", {}).get("sam_checkpoint") or f"weights/{Path(SAM_CHECKPOINT_URLS[model_type]).name}")
    if target.exists():
        return target
    root = Path(search_root)
    if root.exists():
        for hit in root.rglob(f"sam_{model_type}*.pth"):
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                target.symlink_to(hit)
            except OSError:
                shutil.copy2(hit, target)
            print(f"[env] Dùng trọng số SAM có sẵn: {hit}")
            return target
    if not download:
        return None
    url = SAM_CHECKPOINT_URLS[model_type]
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"[env] Tải trọng số SAM {model_type} từ {url} ...")
    try:
        urllib.request.urlretrieve(url, target)
    except Exception as exc:  # noqa: BLE001
        print(f"[env] Tải SAM thất bại: {exc}. Tool sẽ dùng phân đoạn theo màu.")
        return None
    return target


def load_kaggle_secrets(names: tuple[str, ...] = ("HF_TOKEN", "GEMINI_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY")) -> list[str]:
    """Nạp secret của Kaggle vào biến môi trường (bỏ qua secret không tồn tại).

    Args:
        names: Tên secret.

    Returns:
        Danh sách tên đã nạp.
    """
    loaded = []
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore
    except ImportError:
        return loaded
    client = UserSecretsClient()
    for name in names:
        try:
            val = client.get_secret(name)
        except Exception:  # noqa: BLE001
            continue
        if val:
            os.environ[name] = val
            loaded.append(name)
    if "HF_TOKEN" in loaded:
        os.environ.setdefault("HUGGING_FACE_HUB_TOKEN", os.environ["HF_TOKEN"])
    return loaded


def code_version(root: Path = PROJECT_ROOT) -> dict[str, str | None]:
    """Phiên bản code: đọc .git/HEAD trực tiếp (không gọi lệnh git).

    Args:
        root: Gốc project.

    Returns:
        Dict {branch, commit}.
    """
    head = root / ".git" / "HEAD"
    if not head.exists():
        return {"branch": None, "commit": None}
    ref = head.read_text(encoding="utf-8").strip()
    if ref.startswith("ref:"):
        ref_path = ref.split(" ", 1)[1]
        commit_file = root / ".git" / ref_path
        commit = commit_file.read_text(encoding="utf-8").strip() if commit_file.exists() else None
        if commit is None and (root / ".git" / "packed-refs").exists():
            for line in (root / ".git" / "packed-refs").read_text(encoding="utf-8").splitlines():
                if line.endswith(ref_path):
                    commit = line.split(" ")[0]
        return {"branch": ref_path.removeprefix("refs/heads/"), "commit": commit}
    return {"branch": None, "commit": ref}


def environment_snapshot() -> dict[str, Any]:
    """Ảnh chụp môi trường (ghi vào run_config.json).

    Returns:
        Dict thông tin môi trường.
    """
    versions: dict[str, str | None] = {}
    for mod in ("torch", "transformers", "accelerate", "bitsandbytes", "PIL", "cv2", "easyocr", "pytesseract", "segment_anything"):
        try:
            m = __import__(mod)
            versions[mod] = getattr(m, "__version__", "ok")
        except Exception:  # noqa: BLE001
            versions[mod] = None
    tess = None
    if shutil.which("tesseract"):
        res = subprocess.run(["tesseract", "--version"], capture_output=True, text=True)
        tess = (res.stdout or res.stderr).splitlines()[0] if (res.stdout or res.stderr) else None
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "kaggle": is_kaggle(),
        "gpus": gpu_report(),
        "packages": versions,
        "tesseract": tess,
        "code": code_version(),
    }
