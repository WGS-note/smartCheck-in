import time
import yaml

from ultralytics import YOLO

from src.config import settings


class SmartTrainer:

    def __init__(self, config_path):

        with open(config_path, 'r') as f:
            self.cfg = yaml.safe_load(f)

        self.model = YOLO(model=self.cfg['model_path'], task="detect", verbose=self.cfg['train']['verbose'])


    def run(self):

        sss = time.time()

        self.model.train(
            **self.cfg['train'],
            **self.cfg['hyp']
        )

        print(f"[INFO] Training finished, use time: {time.time() - sss}")
        print(f"[INFO] Exporting to {self.cfg['export']['format']}...")

        success = self.model.export(**self.cfg['export'])

        print(f"[INFO] Exporting finished: {success}")


    def export(self, model_path):

        model = YOLO(model_path)
        success = model.export(**self.cfg['export'])

        print(f"[INFO] Exporting finished: {success}")



if __name__ == "__main__":
    """
    """

    trainer = SmartTrainer(settings.TRAINER_CONFIG_PATH)   # TODO: 训练解耦   args path
    trainer.run()

    # trainer.export("/root/autodl-tmp/smartCheck-in/runs/detect/smart_visit/test_data310/weights/best.pt")

