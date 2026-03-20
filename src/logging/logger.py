import os
import logging
from logging.handlers import RotatingFileHandler
import colorlog



class LoggerWriter:
    def __init__(self, logger_instance, level=logging.INFO):
        self.logger = logger_instance
        self.level = level
        self.buffer = []

    def write(self, message):
        # print 默认末尾有换行符，logger 也有换行符，这里要处理掉多余的换行
        if message != '\n':
            self.logger.log(self.level, message.rstrip())

    def flush(self):
        pass



def configure_logger(service_name, log_dir="./logs"):
    """配置独立日志记录器，为每个服务实例创建一个日志文件。

    Args:
        service_name: 唯一标识服务实例的名称或标识符
        log_dir: 日志文件保存的目录，默认为当前目录下的 logs 文件夹

    Returns:
        logging.Logger: 配置好的日志记录器
    """

    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger(service_name)
    logger.setLevel(logging.DEBUG)

    if logger.hasHandlers():
        return logger

    # 定义控制台输出的颜色格式
    console_formatter = colorlog.ColoredFormatter(
        '%(log_color)s%(asctime)s - %(levelname)s - %(message)s',
        datefmt=None,
        log_colors={
            'DEBUG': 'cyan',
            'INFO': 'green',
            'WARNING': 'yellow',
            'ERROR': 'red',
            'CRITICAL': 'red,bg_white',
        }
    )

    # 文件输出的格式（保持无颜色）
    file_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')

    # 创建并配置文件处理器
    log_filename = os.path.join(log_dir, f"{service_name}.log")
    file_handler = RotatingFileHandler(log_filename, maxBytes=10*1024*1024, backupCount=3)
    file_handler.setFormatter(file_formatter)

    # 创建并配置控制台处理器（使用带颜色的格式）
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(console_formatter)

    # 为记录器添加处理器
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger
