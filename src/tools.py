import re
import time
from pathlib import Path
import traceback

import numpy as np
import cv2
import torch
from ultralytics.utils import (
    ASSETS,
    LOGGER,
    colorstr,
)

from src.config import settings


def check_amp_avoid(model):
    """Check the PyTorch Automatic Mixed Precision (AMP) functionality of a YOLO model.

    If the checks fail, it means there are anomalies with AMP on the system that may cause NaN losses or zero-mAP
    results, so AMP will be disabled during training.

    Args:
        model (torch.nn.Module): A YOLO model instance.

    Returns:
        (bool): Returns True if the AMP functionality works correctly with YOLO model, else False.

    Examples:
        >>> from ultralytics import YOLO
        >>> from ultralytics.utils.checks import check_amp
        >>> model = YOLO("yolo26n.pt").model.cuda()
        >>> check_amp(model)
    """
    from ultralytics.utils.torch_utils import autocast

    device = next(model.parameters()).device  # get model device
    prefix = colorstr("AMP: ")
    if device.type in {"cpu", "mps"}:
        return False  # AMP only used on CUDA devices
    else:
        # GPUs that have issues with AMP
        pattern = re.compile(
            r"(nvidia|geforce|quadro|tesla).*?(1660|1650|1630|t400|t550|t600|t1000|t1200|t2000|k40m)", re.IGNORECASE
        )

        gpu = torch.cuda.get_device_name(device)
        if bool(pattern.search(gpu)):
            LOGGER.warning(
                f"{prefix}checks failed ❌. AMP training on {gpu} GPU may cause "
                f"NaN losses or zero-mAP results, so AMP will be disabled during training."
            )
            return False

    def amp_allclose(m, im):
        """All close FP32 vs AMP results."""
        batch = [im] * 8
        imgsz = max(256, int(model.stride.max() * 4))  # max stride P5-32 and P6-64
        a = m(batch, imgsz=imgsz, device=device, verbose=False)[0].boxes.data  # FP32 inference
        with autocast(enabled=True):
            b = m(batch, imgsz=imgsz, device=device, verbose=False)[0].boxes.data  # AMP inference
        del m
        return a.shape == b.shape and torch.allclose(a, b.float(), atol=0.5)  # close to 0.5 absolute tolerance

    im = ASSETS / "bus.jpg"  # image to check
    LOGGER.info(f"{prefix}running Automatic Mixed Precision (AMP) checks...")
    warning_msg = "Setting 'amp=True'. If you experience zero-mAP or NaN losses you can disable AMP with amp=False."
    try:
        from ultralytics import YOLO

        # assert amp_allclose(YOLO("yolo26n.pt"), im)    #
        assert amp_allclose(YOLO(settings.PRETRAINED_PATH), im)    # √ TODO: 规避自动下载模型
        LOGGER.info(f"{prefix}checks passed ✅")
    except ConnectionError:
        LOGGER.warning(f"{prefix}checks skipped. Offline and unable to download YOLO26n for AMP checks. {warning_msg}")
    except (AttributeError, ModuleNotFoundError):
        LOGGER.warning(
            f"{prefix}checks skipped. "
            f"Unable to load YOLO26n for AMP checks due to possible Ultralytics package modifications. {warning_msg}"
        )
    except AssertionError:
        LOGGER.error(
            f"{prefix}checks failed. Anomalies were detected with AMP on your system that may lead to "
            f"NaN losses or zero-mAP results, so AMP will be disabled during training."
        )
        return False
    return True


def read_image(img_path, toRGB=True):
    """Read the image and convert it to RGB

    Args:
        img_path (str | Path): image path
        toRGB (bool): BGR -> RGB

    Returns:
        image_array (ndarray): RGB array
    """
    image_array = cv2.imread(str(img_path))

    if toRGB:
        image_array = cv2.cvtColor(image_array, cv2.COLOR_BGR2RGB)

    return image_array


def cleanup_old_files(target_dir: str, expire_seconds: int):
    """
    清理指定目录下过期的文件

    Args:
        target_dir: 绝对路径字符串
        expire_seconds: 过期时间（秒），例如 600 代表 10 分钟
    """
    target_path = Path(target_dir)

    if not target_path.exists():
        return

    now = time.time()
    count = 0

    try:
        # 遍历目录下的所有文件
        for file in target_path.iterdir():

            if file.is_file():
                # 获取文件的最后修改时间 (mtime)
                file_age = now - file.stat().st_mtime

                if file_age > expire_seconds:
                    try:
                        file.unlink() # 删除文件
                        count += 1
                    except Exception as e:
                        # 防止因为文件被占用等原因导致整个循环中断
                        print(f"[ERROR] Failed to delete {file.name}: {e}")

        if count > 0:
            print(f"【SmartCheck-In】 Cleanup finished: removed {count} expired cache files.")

    except Exception as e:
        print(f"【SmartCheck-In】 Error during cleanup_old_files: {e}")
        exc_traceback = traceback.format_exc()
        raise Exception(exc_traceback)


def target_count(detection_lst, target):
    """检测结果目标计数

    Args:
        detection_lst (List[List[Dict]]): 检测结果列表: [[{label, conf, bbox, center},],], 若未检测到目标，返回空 []
        target (str): person | id_card

    Returns:
        int
    """
    res_count = sum(1 for d in detection_lst if d['label'] == target)
    return res_count


def cosine_similarity(vec1, vec2):
    """(A · B) / (||A|| * ||B||)

    Args:
        vec1 (List[float]): face vector, dim [512]
        vec2 (List[float]): face vector, dim [512]

    Returns:
        float
    """
    v1 = np.array(vec1)
    v2 = np.array(vec2)
    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))


def matrix_cosine_similarity(vec_lst):
    """矩阵点积余弦

    Args:
        vec_lst (List[List[float]]): dim [[512],...], len = B

    Returns:
        List[float]: 点积后的上三角, dim [B,]
    """

    matrix = np.array(vec_lst)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    matrix_normed = matrix / (norms + 1e-9)

    sim_matrix = np.dot(matrix_normed, matrix_normed.T)

    n = sim_matrix.shape[0]
    iu1 = np.triu_indices(n, k=1)
    similarities = sim_matrix[iu1]

    similarities = [round(sim, 4) for sim in similarities.tolist()]

    return similarities



if __name__ == '__main__':
    """
    """

