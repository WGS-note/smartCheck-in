from pathlib import Path

import numpy as np
import torch

from src.config import settings
from src.core import SmartDetector, SmartRecognizer
from src.core import Store


def batch_face_sim(target_img, img_dir):
    """人脸相似验证
    """
    print("\n==============================\n")

    use_time, detection_lst = smart_detector.detect(target_img, iou=0.75)

    print("[DEBUG] detect use time: ", use_time)
    print("[DEBUG] detection_lst: ", detection_lst)

    # 测试时一个图片只有1个人脸
    target_bbox = smart_recognizer.faces_bbox_extract(detection_lst)
    target_array = smart_recognizer.faces_extract(target_img, target_bbox)
    faces_embedding = smart_recognizer.recognize(target_array)
    print("[DEBUG] target face array :", target_array.shape)
    print("[DEBUG] target face emb array :", faces_embedding.shape)

    # 测试时一个图片只有1个人脸
    tmp_path_lst = []
    tmp_bbox_lst = []
    tmp_emb_lst = []
    for tmp_path in Path(img_dir).iterdir():
        use_time, tmp_detection_lst = smart_detector.detect(tmp_path)
        tmp_bbox = smart_recognizer.faces_bbox_extract(tmp_detection_lst)

        if tmp_bbox is None or len(tmp_bbox) == 0:
            print(f"[DEBUUG] tmp_path: {tmp_path}, >>> no goal")
            continue

        tmp_array = smart_recognizer.faces_extract(tmp_path, tmp_bbox)
        tmp_embedding = smart_recognizer.recognize(tmp_array)

        for i in range(tmp_array.shape[0]):
            # 测试时一个图片只有1个人脸
            tmp_path_lst.append(tmp_path)
            tmp_bbox_lst.append(tmp_bbox[i])
            tmp_emb_lst.append(tmp_embedding[i : i+1, :])

        print("[DEBUG] ing...: ", tmp_path, tmp_array.shape, tmp_embedding.shape)

    tmp_emb_array = np.concatenate(tmp_emb_lst, axis=0)
    print("[DEBUG] tmp_emb_array: ", tmp_emb_array.shape)

    sim_array = smart_recognizer.batch_face_similarity(faces_embedding, tmp_emb_array)

    for tmp_path, tmp_sim in zip(tmp_path_lst, sim_array.flatten()):
        print(f"[DEBUG] tmp_path: {Path(tmp_path).name}, sim: {tmp_sim}")


def insert_face():
    """人脸入库
    """

    person_id = "LXTEST01"




if __name__ == '__main__':
    """
    python -m tests.face_insert
    """

    """ ========== 人脸相似验证 ========== """
    detect_model_path = "/root/autodl-tmp/smartCheck-in/runs/detect/smart_visit/test_data310/weights/best.onnx"

    smart_detector = SmartDetector(config_path=settings.TRAINER_CONFIG_PATH, model_path=detect_model_path)
    smart_recognizer = SmartRecognizer(model_path=settings.PRETRAINED_RECOGNITION_PATH, device="cpu")

    # same_face = "/root/autodl-tmp/smartCheck-in/data/same_face/person_{}"

    # # batch_face_sim(same_face.format("1") + "/origin.jpg", same_face.format("1"))
    # # batch_face_sim(same_face.format("2") + "/origin.jpg", same_face.format("2"))
    # # batch_face_sim(same_face.format("3") + "/origin.jpg", same_face.format("3"))

    # for i_1, i_2 in [("1", "2"), ("1", "3"), ("2", "1"), ("2", "3"), ("3", "1"), ("3", "2")]:
    #     batch_face_sim(same_face.format(i_1) + "/origin.jpg", same_face.format(i_2))
    #     print(f"============================== ↑ {i_1} → {i_2} ==============================")
    #     print("\n\n\n")

    """ ========== 人脸入库 ========== """

    store = Store(qdrant_url=settings.QDRANT_URL)


