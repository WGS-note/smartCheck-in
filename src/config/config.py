import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

class Settings:

    ROOT_PATH = Path(os.getenv("ROOT_PATH", "."))
    CKPT_PATH = Path(str(ROOT_PATH / "ckpts"))
    DATA_PATH = Path(str(ROOT_PATH / "data"))
    CONFIG_PATH = Path(str(ROOT_PATH / "src/config"))

    DEPLOY_HOST = os.getenv("DEPLOY_HOST")

    PRETRAINED_PATH = Path(str(CKPT_PATH / os.getenv("PRETRAINED_NAME")))
    TRAINER_CONFIG_PATH = Path(str(CONFIG_PATH / os.getenv("TRAINER_CONFIG_NAME")))
    DEPLOY_DETECT_PATH = Path(str(CKPT_PATH / os.getenv("DEPLOY_DETECT_NAME")))
    VIS_DIR_PATH = Path(str(DATA_PATH / os.getenv("VIS_DIR_NAME")))

    DETECT_CONF = float(os.getenv("DETECT_CONF"))
    DETECT_IOU = float(os.getenv("DETECT_IOU"))
    DETECT_VIS_DEL = int(os.getenv("DETECT_VIS_DEL"))
    FILTER_IDCARD = float(os.getenv("FILTER_IDCARD"))

    PRETRAINED_RECOGNITION_PATH = Path(str(CKPT_PATH / os.getenv("PRETRAINED_RECOGNITION_NAME")))

    QDRANT_URL = os.getenv("QDRANT_URL")
    CACHE_PERSON_PATH = Path(str(ROOT_PATH / "data" / os.getenv("CACHE_NAME")))

    FACE_THRESHOLD = float(os.getenv("FACE_THRESHOLD"))
    FACE_LIMIT = float(os.getenv("FACE_LIMIT"))


    def __repr__(self):
        """获取所有类属性（排除内置和方法）
        """
        attrs = {k: v for k, v in self.__class__.__dict__.items()
                 if not k.startswith('_') and not callable(v)}

        # 计算最长键名用于对齐
        max_len = max(len(k) for k in attrs.keys())

        # 格式化每行：键名右对齐，值左对齐
        lines = [f"  {k:>{max_len}} : {v}" for k, v in attrs.items()]

        return f"{self.__class__.__name__}(\n" + "\n".join(lines) + "\n)"


settings = Settings()


if __name__ == '__main__':
    """
    python -m src.config.config
    """

    print(settings)
