from ast import List
import time
from pathlib import Path
import yaml
from typing import List

import numpy as np
import cv2
from ultralytics import YOLO

from src.config import settings
from src.tools import read_image



class SmartDetector:
    # TODO: 解耦

    def __init__(self, config_path, model_path, device="cpu", classes=["id_card", "person"]):

        with open(config_path, 'r') as f:
            self.cfg = yaml.safe_load(f)

        self.imgsz = self.cfg['train']['imgsz']
        self.device = device
        self.classes = classes

        self.model = YOLO(Path(model_path), task="detect")

        print(f"Load【SmartDetector】model from {model_path}")

        self._warm_up()


    def _warm_up(self):
        print("【SmartDetector】model warm up......")

        use_time, _ = self.detect(str(settings.ROOT_PATH / Path('assets/my.jpg')))

        print(f"【SmartDetector】model warm up use time: {use_time}")


    def detect(self, source, conf=0.25, iou=0.7, filter_conf={"id_card": 0.6}, save_path=None, save_sub_img=False):
        """单张图片 人脸 工牌 检测

        Args:
            source (str | np.ndarray): 图像路径 or BGR ndarray
            conf (float, optional): 置信度阈值
            iou (float, optional): nms iou 阈值
            filter_conf (Dict, optional): 后过滤
            save_path (str, optional): save path
            save_sub_img (bool, optional): save target subgraph

        Returns:
            use_time (float): use time
            detection_lst (List[Dict]): 检测结果列表: [{label, conf, bbox, center},], 若未检测到目标，返回空 []
        """

        if isinstance(source, (str, Path)):
            if not Path(source).exists():
                raise FileNotFoundError(f"[ERROR] 图像路径不存在: {source}")

            source = read_image(source, toRGB=False)

        elif isinstance(source, np.ndarray):
            if len(source.shape) != 3:
                raise ValueError(f"[ERROR] 输入的 numpy 数组维度错误，期望 3 维 (H, W, C)，得到 {source.shape}")

        else:
            raise TypeError(f"[ERROR] 不支持的输入类型: {type(source)}。仅支持 str, Path 或 np.ndarray")

        start_time = time.time()

        results = self.model.predict(
                    source=source,
                    device=self.device,
                    imgsz=self.imgsz,
                    conf=conf,
                    iou=iou,
                    verbose=False
                )

        use_time = round(time.time() - start_time, 4)

        detection_lst = self._bbox_extract(results, filter_conf=filter_conf)[0]

        if save_path:
            # result = results[0]   # 单张检测可视化
            # cv2.imwrite(save_path, result.plot())

            self._visualize_and_save(source, detection_lst, save_path, save_sub_img)

        return use_time, detection_lst


    def boundary_align(self, bboxs: List[float] | np.ndarray, img_size: List[int]):
        """对边界框坐标进行边界对齐，确保其不超出图像范围

        Args:
            bboxs (list[float] | np.ndarray): x1, y1, x2, y2
            img_size (list[int]): 原图高height、宽width

        Returns:
            list[int]: 对齐后的边界框像素坐标, 所有值均为 int 类型且处于 [0, source_w/h] 范围内
        """
        if isinstance(bboxs, np.ndarray):
            bboxs = bboxs[0].tolist()

        source_h, source_w = img_size
        x1, y1, x2, y2 = bboxs

        x1 = max(0, min(int(x1), source_w))
        y1 = max(0, min(int(y1), source_h))
        x2 = max(0, min(int(x2), source_w))
        y2 = max(0, min(int(y2), source_h))

        return [x1, y1, x2, y2]


    def batch_detect(self, source_dir, conf=0.25, iou=0.5, save=False, name="batch_test"):
        """批量 人脸 工牌 检测

        Args:
            source_dir (str): 图像目录
            conf (float, optional): 置信度阈值
            iou (float, optional): nms iou 阈值
            save (str, optional): 可视化保存
            name (str, optional): 保存的项目名, 位于 ./runs/detect/

        Returns:
            use_time (float): use time
            detection_lst (List[List[Dict]]): 支持 batch 检测, 检测结果列表: [[{label, conf, bbox, center},],], 若未检测到目标，返回空 []
        """
        start_time = time.time()
        save_txt, save_conf = save, save

        results = self.model.predict(
            source=source_dir,
            imgsz=self.imgsz,
            conf=conf,
            iou=iou,
            save=save,
            save_txt=save_txt,
            save_conf=save_conf,
            name=name
        )

        use_time = time.time() - start_time

        detection_lst = self._bbox_extract(results)

        return use_time, detection_lst


    def _bbox_extract(self, results, filter_conf={"id_card": 0.6}):
        """提取检测相关信息

        Args:
            results (List[ultralytics.engine.results.Results]): model detection results
            filter_conf (Dict, optional): 将类别分开进行后过滤

        Returns:
            detection_lst (List[List[Dict]]): 支持 batch 检测, 检测结果列表: [[{label, conf, bbox, center},],], 若未检测到目标，返回空 []
        """

        detection_lst = []

        for result in results:

            sub_lst = []
            for box in result.boxes:
                cls_id = int(box.cls[0].item())

                label = result.names[cls_id]
                conf = round(float(box.conf.numpy()[0]), 4)

                # 适配不同精度检测的后过滤
                if filter_conf and filter_conf.get(label):
                    if conf < filter_conf.get(label):
                        continue

                sub_lst.append({
                    "label": label,
                    "conf": conf,
                    "bbox": box.xyxy.numpy()[0].tolist(),
                    "center": box.xywh.numpy()[0].tolist(),
                })

            detection_lst.append(sub_lst)

        return detection_lst


    def _visualize_and_save(self, source, detection_lst, save_path, save_sub_img):
        """自定义可视化保存

        Args:
            source (np.ndarray): BGR ndarray
            detection_lst (List[Dict]): 检测结果列表: [{label, conf, bbox, center},], 若未检测到目标，返回空 []
            save_path (str): save path
            save_sub_img (bool, optional): save target subgraph
        """

        if not detection_lst or len(detection_lst) == 0:
            cv2.imwrite(save_path, source)
            return

        vis_source = source.copy()

        style_map = {
            'id_card': ((255, 0, 0), (255, 255, 255)),  # 蓝色背景 + 白色字
            'person': ((255, 255, 0), (0, 0, 0))        # 青色背景 + 黑色字
        }

        # 只画框 (底层)
        for det in detection_lst:
            x1, y1, x2, y2 = map(int, det['bbox'])
            label = det['label']
            bgr_color, _ = style_map[label]
            cv2.rectangle(vis_source, (x1, y1), (x2, y2), bgr_color, 2)

        # 画标签背景和文字 (顶层，确保覆盖交汇处的框线)
        for det in detection_lst:
            x1, y1, x2, y2 = map(int, det['bbox'])
            label = det['label']
            conf = det['conf']
            bgr_color, text_color = style_map[label]

            text = f"{label} {conf:.2f}"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.55
            thickness = 1

            (text_width, text_height), _ = cv2.getTextSize(text, font, font_scale, thickness)

            padding = 5
            rect_height = text_height + padding * 2

            # 边界处理：防止标签出界
            if y1 - rect_height < 0:
                t_y1, t_y2 = y1, y1 + rect_height
                text_y = y1 + text_height + padding
            else:
                t_y1, t_y2 = y1 - rect_height, y1
                text_y = y1 - padding

            # 绘制实色标签背景 (稍微加宽 1 像素以完美覆盖边框连接处)
            cv2.rectangle(vis_source, (x1 - 1, t_y1), (x1 + text_width + padding, t_y2), bgr_color, -1)

            # 绘制文字
            cv2.putText(vis_source, text, (x1 + 2, text_y),
                        font, font_scale, text_color, thickness, cv2.LINE_AA)

        cv2.imwrite(save_path, vis_source)

        # 截取出子图保存
        if save_sub_img:
            save_path = Path(save_path)
            parent_dir, sub_name, suffix = save_path.parent, save_path.stem, save_path.suffix
            source_h, source_w = source.shape[:2]

            for i, box in enumerate(detection_lst):
                x1, y1, x2, y2 = self.boundary_align(box["bbox"], [source_h, source_w])
                crop = source[y1:y2, x1:x2]
                cv2.imwrite(str(parent_dir / f"{sub_name}_sub{i}{suffix}"), crop)


    def validate_dataset(self, data_yaml, conf=0.25, iou=0.5, split='test', name='test_data'):
        """测试集批量验证

        Args:
            data_yaml (str): train yaml path
            conf (float, optional): 置信度阈值
            iou (float, optional): nms iou 阈值
            split (str, optional): 分割方式: val、test
            name (str, optional): 保存目录名, 位于 ./runs/detect/
        """
        print(f"Starting validation on {split} set...")

        metrics = self.model.val(
            data=data_yaml,
            split=split,
            imgsz=self.imgsz,
            conf=conf,
            iou=iou,
            save_txt=True,
            save_conf=True,
            visualize=True,
            name=name,
        )

        print("-" * 30)
        print(f"Validation Results for {name}:")
        print(f"mAP50-95: {metrics.box.map:.4f}")
        print(f"mAP50:    {metrics.box.map50:.4f}")
        print(f"Precision: {metrics.box.mp:.4f}")
        print(f"Recall:    {metrics.box.mr:.4f}")
        print("-" * 30)
        return metrics



if __name__ == '__main__':
    """
    python -m src.core.detector
    """

    # model_path = "/root/autodl-tmp/smartCheck-in/runs/detect/smart_visit/test_data310/weights/best.onnx"
    # model_path = "/root/autodl-tmp/smartCheck-in/runs/detect/smart_visit/check-in_data_1/weights/best.onnx"
    # model_path = "/root/autodl-tmp/smartCheck-in/runs/detect/smart_visit/check-in_data_12/weights/best.onnx"
    # model_path = "/root/autodl-tmp/smartCheck-in/runs/detect/smart_visit/check-in_data_2/weights/best.onnx"
    # model_path = "/root/autodl-tmp/smartCheck-in/runs/detect/smart_visit/check-in_data_22/weights/best.onnx"    # × V1    check-in_data_22
    model_path = "/root/autodl-tmp/smartCheck-in/runs/detect/smart_visit/check-in_data_23/weights/best.onnx"    #   V1  check-in_data_23

    smart_detector = SmartDetector(config_path=settings.TRAINER_CONFIG_PATH, model_path=model_path,)

    use_time, detection_lst = smart_detector.detect(
        # "/root/autodl-tmp/smartCheck-in/assets/企业微信截图_17719271988547.png",
        "/root/autodl-tmp/smartCheck-in/assets/企业微信截图_17719271557044.png",
        # "/root/autodl-tmp/smartCheck-in/assets/20260123130004.jpg",
        # "/root/autodl-tmp/smartCheck-in/assets/20260202110549.jpg",
        # "/root/autodl-tmp/smartCheck-in/assets/my.jpg",
        # "/root/autodl-tmp/smartCheck-in/data/same_face/person_1/1_12.jpg",
        # "/root/autodl-tmp/smartCheck-in/data/same_face/person_1/1_11.jpg",
        # "/root/autodl-tmp/smartCheck-in/data/same_face/person_2/2_10.jpg",
        # "/root/autodl-tmp/smartCheck-in/data/same_face/person_3/3_23_ce.jpg",
        save_path="/root/autodl-tmp/smartCheck-in/output/test.jpg", save_sub_img=True)

    print(use_time)
    print(detection_lst)

    # use_time, detection_lst = smart_detector.batch_detect(source_dir="./assets", save=False, name="batch_test")
    # for tmp in detection_lst:
    #     print(tmp, "\n")

    # # smart_detector.validate_dataset("/root/autodl-tmp/smartCheck-in/src/config/test_data3.yaml", split='test', name='test_data')
    # smart_detector.validate_dataset("/root/autodl-tmp/smartCheck-in/src/config/check-in_data_1.yaml", split='test', name='check-in_data_1_test')
    # smart_detector.validate_dataset("/root/autodl-tmp/smartCheck-in/src/config/check-in_data_2.yaml", conf=0.6, iou=0.45, split='test', name='check-in_data_2_test')

