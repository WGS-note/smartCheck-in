import time
from pathlib import Path

import numpy as np
import cv2
import torch
from facenet_pytorch import InceptionResnetV1, fixed_image_standardization
from facenet_pytorch.models.utils.detect_face import extract_face

from src.config import settings
from src.tools import read_image



class SmartRecognizer:

    def __init__(self, model_path, device="cpu"):

        self.model_path = model_path
        self.device = device

        self.recognition_model = InceptionResnetV1(device=self.device)
        self.recognition_model.logits = torch.nn.Linear(512, 8631)
        self.recognition_model.load_state_dict(torch.load(self.model_path))
        self.recognition_model.eval().to(self.device)

        print(f"Load【SmartRecognizer】model from {model_path}")

        self._warm_up()


    @staticmethod
    def export(model_path):
        # 验证转换损失
        pass


    def _warm_up(self):
        print("【SmartRecognizer】model warm up......")

        tmp_emb = torch.randn(1, 3, 160, 160).to(self.device)
        use_time, _ = self.recognize(tmp_emb)

        print(f"【SmartRecognizer】model warm up use time: {use_time}")


    def faces_bbox_extract(self, detection_lst):
        """人脸 bbox 提取, 用于人脸提取

        Args:
            detection_lst (List[List[Dict]]): 检测结果列表: [[{label, conf, bbox, center},],], 若未检测到目标，返回空 []

        Returns:
            bboxes (List[List[float]]): face bbox
        """
        bboxes = []

        for item in detection_lst:
            if item["label"] == "person":
                bboxes.append(item["bbox"])

        return bboxes


    def faces_extract(self, image, bboxes, toRGB=True, image_size=160, margin=0, post_process=True, save_path=None):
        '''单图人脸提取, 用于 vggface 的识别

        Args:
            image (np.ndarray | str): image array or image path
            bbox (List[float]): [x1, y1, x2, y2]
            toRGB (bool): BGR -> RGB
            image_size (int): 160 为 facenet-irse50 vgg2 训练尺寸
            margin: 边框需增加的边距, 默认无
            post_process: 标准化
            save_path: 裁切的人脸保存路径

        Returns:
            faces_cropped (torch.Tensor): [B, 3, 160, 160]
        '''

        if isinstance(image, (str, Path)):
            if not Path(image).exists():
                raise FileNotFoundError(f"[ERROR] 图像路径不存在: {image}")

            image = read_image(image, toRGB=False)

        if toRGB:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        faces_list = []

        for bbox in bboxes:
            face_cropped = extract_face(image, bbox, image_size, margin, save_path)

            if post_process:
                face_cropped = fixed_image_standardization(face_cropped)

            faces_list.append(face_cropped)

        faces_cropped = torch.stack(faces_list)

        return faces_cropped


    @torch.no_grad()
    def recognize(self, faces_cropped: torch.Tensor):
        '''单图人脸识别, 返回人脸 embedding

        Args:
            faces_cropped (torch.Tensor): cropped face, [B, 3, 160, 160]

        Returns:
            faces_embedding (np.ndarray): [B, 512]
        '''
        start_time = time.time()

        faces_embedding = self.recognition_model(faces_cropped.to(self.device))

        use_time = round(time.time() - start_time, 4)

        return use_time, faces_embedding.cpu().numpy()


    @staticmethod
    def face_similarity(face1_emb, face2_emb, method='cosine'):
        """人脸相似计算

        Args:
            face1_emb (np.ndarray): [1, 512]
            face2_emb (np.ndarray): [1, 512]
            method (str): 相似度量方式

        Returns:
            sim (float): face similarity
        """

        sim_matrix = SmartRecognizer.batch_face_similarity(face1_emb, face2_emb, method)
        return float(sim_matrix[0, 0])


    @staticmethod
    def batch_face_similarity(face_emb, batch_face_embs, method='cosine'):
        """批量人脸相似计算

        Args:
            face_emb (np.ndarray): [1, 512]
            batch_face_embs (np.ndarray): [B, 512]
            method (str): 相似度量方式

        Returns:
            sim (np.ndarray): face similarity, [1, B]
        """

        face_emb = np.atleast_2d(face_emb)                # [1, 512]
        batch_face_embs = np.atleast_2d(batch_face_embs)  # [B, 512]

        if method == 'cosine':
            dot_product = np.dot(face_emb, batch_face_embs.T)   # [1, B]
            norm_target = np.linalg.norm(face_emb, axis=1, keepdims=True)
            norm_batch = np.linalg.norm(batch_face_embs, axis=1, keepdims=True).T
            sim = dot_product / (norm_target * norm_batch + 1e-8)

        elif method == 'euclidean':
            diff = face_emb - batch_face_embs    # [B, 512]
            dist = np.linalg.norm(diff, axis=1)  # [B]
            sim = dist.reshape(1, -1)

        else:
            raise ValueError(f"[ERROR] This similarity measure is not supported: {method}")

        return sim



if __name__ == '__main__':
    """
    python -m src.core.recognizer
    """

    # img_path = "./assets/20260202110549.jpg"
    img_path = "./assets/企业微信截图_17719271557044.png"
    img_array = read_image(img_path, toRGB=False)

    from src.core import SmartDetector
    # model_path = "/root/autodl-tmp/smartCheck-in/runs/detect/smart_visit/test_data310/weights/best.onnx"
    model_path = "/home/wangguisen/projects/smartCheck-in/ckpts/smart_detect_best.onnx"
    smart_detector = SmartDetector(config_path=settings.TRAINER_CONFIG_PATH, model_path=model_path,)

    # use_time, detection_lst = smart_detector.detect(img_array, save_path="/root/autodl-tmp/smartCheck-in/output/test.jpg", save_sub_img=True)
    use_time, detection_lst = smart_detector.detect(img_array)

    print("[DEBUG] detect use time: ", use_time)
    print("[DEBUG] detect result: ", detection_lst)

    smart_recognizer = SmartRecognizer(model_path=settings.PRETRAINED_RECOGNITION_PATH, device="cpu")

    bboxes = smart_recognizer.faces_bbox_extract(detection_lst)
    print("[DEBUG] bboxes: ", bboxes)

    faces_cropped = smart_recognizer.faces_extract(img_array, bboxes, toRGB=True, save_path="./output/test_face.jpg")
    print("[DEBUG] face_cropped shape: ", faces_cropped.shape)

    use_time, faces_embedding = smart_recognizer.recognize(faces_cropped)
    print("[DEBUG] faces_embedding: ", faces_embedding.shape)
    print("[DEBUG] get_face_emb use time: ", use_time)

    norm = np.linalg.norm(faces_embedding)
    print(f"[DEBUG] 向量模长为: {norm}")
    print(faces_embedding)
