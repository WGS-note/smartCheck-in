import os
import sys
import asyncio
import argparse
import logging
from pathlib import Path
import uuid
import traceback
from typing import List
import shutil

import numpy as np
import cv2
import uvicorn
from contextlib import asynccontextmanager
from fastapi import FastAPI, File, UploadFile, Form, BackgroundTasks
from fastapi.staticfiles import StaticFiles

from src.config import settings
from src.logging import configure_logger, LoggerWriter
from src.tools import cleanup_old_files
from src.core import SmartDetector, SmartRecognizer, Store
from src.schema import *
from src.tools import read_image, target_count



parser = argparse.ArgumentParser()
parser.add_argument("--host", type=str, default="0.0.0.0")
parser.add_argument("--port", type=int, default=9989)
parser.add_argument("--workers", type=int, default=1)
parser.add_argument("--test", action="store_true", help="test mode")
args = parser.parse_args()



logger = None
smart_detector = None
smart_recognizer = None
store = None

# 可视化图片缓存目录
settings.VIS_DIR_PATH.mkdir(parents=True, exist_ok=True)



@asynccontextmanager
async def lifespan(app: FastAPI):
    """管理全局资源初始化/释放
    """

    global logger, smart_detector, smart_recognizer, store

    if args.test:
        logger_name = "test_smartCheck-In_api"
    else:
        logger_name = "smartCheck-In_api"

    logger = configure_logger(service_name=logger_name, log_dir="./logs")

    sys.stdout = LoggerWriter(logger, logging.INFO)
    sys.stderr = LoggerWriter(logger, logging.ERROR)

    cleanup_old_files(settings.VIS_DIR_PATH, settings.DETECT_VIS_DEL)

    store = Store(qdrant_url=settings.QDRANT_URL)

    # 人脸、工牌 检测
    smart_detector = SmartDetector(
        config_path=settings.TRAINER_CONFIG_PATH,
        model_path=settings.DEPLOY_DETECT_PATH,
        device="cpu",
        classes=["id_card", "person"]
    )

    # 人脸 识别
    smart_recognizer = SmartRecognizer(
        model_path=settings.PRETRAINED_RECOGNITION_PATH,
        device="cpu"
    )

    # TODO: 衣着分割

    logger.info("【SmartCheck-In】 Models initialized successfully.")
    yield
    logger.info("【SmartCheck-In】 Service shutting down...")



app = FastAPI(title="SmartCheck-In API", lifespan=lifespan)

# 挂载静态目录
app.mount("/smart_detect_vis", StaticFiles(directory=str(settings.VIS_DIR_PATH)), name="smart_detect_vis")



async def delay_delete_file(file_path, delay=600):
    """延迟删除缓存的可视化图片
    """

    await asyncio.sleep(delay)

    try:
        if os.path.exists(file_path):
            os.remove(file_path)
            logger.info(f"【SmartCheck-In】Successfully deleted expired visualization file: {file_path}")

    except Exception as e:
        logger.error(f"【SmartCheck-In】Error deleting file {file_path}: {e}")



@app.post("/smartCheck-In/init_person", response_model=InitResponse)
def init_person_endpoint(
    person_id: str = Form(...),
    person_name: str = Form(...),
    image_files: List[UploadFile] = File(..., description="上传该人员的单张或多张人脸照片")
):
    """初始化人脸入库

    Args:
        person_id (str): person id
        person_name (str): person name
        image_files (List[UploadFile]): 该人员的单张或多张人脸照片 (照片中只能有一个人脸, 即该人员)

    Returns:
        InitResponse
    """

    # e.g.: ./qdrant_storage/raw_images/LXTEST01/
    cache_person_dir = settings.CACHE_PERSON_PATH / person_id
    cache_person_dir.mkdir(parents=True, exist_ok=True)

    try:
        saved_paths = []
        point_name_lst = []

        face_payload_lst = []
        face_vector_lst = []

        for file in image_files:

            filename = person_id + "_" + str(file.filename)               # e.g. LXTEST01_origin.jpg
            file_path = cache_person_dir / Path(filename)

            point_name_lst.append("".join(filename.split(".")[:-1]))      # e.g. LXTEST01_origin

            saved_paths.append(file_path)

        for file_path, point_name, image_file in zip(saved_paths, point_name_lst, image_files):

            image = image_file.file.read()
            image = np.frombuffer(image, np.uint8)
            image = cv2.imdecode(image, cv2.IMREAD_COLOR)

            # 检测
            _, detection_lst = smart_detector.detect(
                source=image,
                conf=settings.DETECT_CONF,
                iou=settings.DETECT_IOU,
                filter_conf=None,
                save_path=None,
            )

            # 单张照片中只能有一个脸, 即该人员人脸
            face_count = target_count(detection_lst, target="person")

            if face_count != 1:
                return InitResponse.set_error(status="fail", message=f"SmartCheck-In init_person Error: {'单张照片中只能有一个脸, 即该人员人脸'}")

            # 识别
            _, face_embedding = face_recognize_endpoint(source=image, detection_lst=detection_lst)
            face_embedding = face_embedding.flatten().tolist()   # [1, 512] -> [512]

            # 装载 payload
            face_payload_lst.append(FacePayload(person_id=person_id, person_name=person_name, img_path=str(file_path)))
            face_vector_lst.append(face_embedding)

            logger.info(f"【init_person】file name: {point_name}, image shape: {image.shape}, face_count: {face_count}, face_embedding: {len(face_embedding)}")

        # 人脸入库
        store.insert_faces_payload(
            person_id=person_id,
            point_name_lst=point_name_lst,
            face_payload_lst=face_payload_lst,
            face_vector_lst=face_vector_lst,
            threshold=settings.FACE_THRESHOLD
        )

        # 本地缓存
        for file_path, file in zip(saved_paths, image_files):

            # 重置指针到文件头
            file.file.seek(0)

            with file_path.open("wb") as buffer:
                shutil.copyfileobj(file.file, buffer)

        logger.info(f"【init_person】 入库成功, person_id: {person_id}, person_name: {person_name}, image_files: {len(image_files)}")

        return InitResponse

    except Exception as e:
        logger.error(f"【init_person】服务端错误: {e}\n{traceback.format_exc()}")
        return InitResponse.set_error(status="fail", message=f"SmartCheck-In init_person Error: {str(e)}")



@app.post("/smartCheck-In/detect", response_model=DetectResponse)
def detect_endpoint(
    background_tasks: BackgroundTasks,
    image_file: UploadFile = File(...),
    person_ids: str = Form(...),
    save_vis: bool = Form(False),
):
    """人脸、工牌 检测

    Args:
        background_tasks (BackgroundTasks): e.g. Delay deletion of visualization pictures
        image_file (UploadFile): 待检测的单张图片
        person_ids (str): 多个 ID 时以逗号分隔: "LX001,LX002"
        save_vis (bool): 是否可视化检测结果, default False

    Returns:
        DetectResponse
    """

    try:

        if save_vis:
            vis_uuid = uuid.uuid4().hex[:10]
            save_path = str(settings.VIS_DIR_PATH / Path(vis_uuid + ".jpg"))
            visual_url = "http://" + settings.DEPLOY_HOST + f":{args.port}" + f"/smart_detect_vis/{vis_uuid}.jpg"
        else:
            save_path = None
            visual_url = ""

        try:
            image = image_file.file.read()
            image = np.frombuffer(image, np.uint8)
            image = cv2.imdecode(image, cv2.IMREAD_COLOR)   # BGR

            if image is None:
                logger.warning("【detect】cv2.imdecode returned None")
                raise ValueError("cv2.imdecode returned None")

        except Exception as e:
            logger.warning("【detect】图片读取失败, 可能上传了无效的图片文件.")
            return DetectResponse.set_error(status="warning", message="Image decode failed. The file may be corrupted or not a valid image.")

        finally:
            image_file.file.close()

        # 人脸、工牌 检测
        _, detection_lst = smart_detector.detect(
            source=image,
            conf=settings.DETECT_CONF,
            iou=settings.DETECT_IOU,
            filter_conf={"id_card": settings.FILTER_IDCARD},
            save_path=save_path
        )

        face_count = target_count(detection_lst, target="person")
        id_card_count = target_count(detection_lst, target="id_card")

        logger.info(f"【detect】save file: {save_path}, visual_url: {visual_url}")
        logger.info(f"【detect】face_count: {face_count}, id_card_count: {id_card_count}")

        if save_path:
            background_tasks.add_task(delay_delete_file, str(save_path), settings.DETECT_VIS_DEL)

        if not detection_lst:
            logger.warning("【detect】无检测结果.")
            return DetectResponse.set_error(status="warning", message="No detection results.")

        # 人脸识别
        _, faces_embedding = face_recognize_endpoint(source=image, detection_lst=detection_lst)   # 一张照片中会有多个脸

        # 人脸验证
        face_verification = store.face_verification(
            person_ids=person_ids,
            faces_embedding=faces_embedding,
            limit=settings.FACE_LIMIT,
            threshold=settings.FACE_THRESHOLD
        )

        return DetectResponse.set_success(
            face_count=face_count,
            id_card_count=id_card_count,
            face_verification=face_verification,
            visual_url=visual_url,
        )

    except Exception as e:
        logger.error(f"【detect】服务端错误: {e}\n{traceback.format_exc()}")
        return DetectResponse.set_error(status="fail", message=f"SmartCheck-In detect Error: {str(e)}")



def face_recognize_endpoint(source, detection_lst):
    """人脸识别

    Args:
        source (np.ndarray): BGR image array
        detection_lst (List[List[Dict]]): 检测结果列表: [[{label, conf, bbox, center},],], 若未检测到目标，返回空 []

    returns:
        use_time (float): use time
        faces_embedding (np.ndarray): np.ndarray [B, 512]
    """

    face_bboxes = smart_recognizer.faces_bbox_extract(detection_lst)

    faces_cropped = smart_recognizer.faces_extract(source, face_bboxes, toRGB=True)

    use_time, faces_embedding = smart_recognizer.recognize(faces_cropped)

    return use_time, faces_embedding



@app.post("/smartCheck-In/clothes_analyzer")
def clothes_analyzer_endpoint():
    pass



if __name__ == '__main__':
    """
    """

    uvicorn.run(
        "src.api:app",
        host=args.host,
        port=args.port,
        workers=args.workers,
        # reload=True,
    )

