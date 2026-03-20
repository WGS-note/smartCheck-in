from pydantic import BaseModel, Field
from typing import Dict, Optional


class FacePayload(BaseModel):
    person_id: str
    person_name: str = Field(default="", description="姓名")
    img_path: str = Field(default="", description="该张脸存储路径")


class InitResponse(BaseModel):
    status: str = "success"
    message: str = "init completed"

    @classmethod
    def set_error(cls, status: str, message: str):
        return cls(status=status, message=message)


class DetectResponse(BaseModel):
    face_count: int = -1
    id_card_count: int = -1
    face_verification: Dict = {}
    visual_url: str = ""
    status: str = "success"
    message: str = "detect completed"

    @classmethod
    def set_error(cls, status: str, message: str):
        return cls(status=status, message=message)

    @classmethod
    def set_success(cls, face_count, id_card_count, face_verification, visual_url):
        return cls(face_count=face_count, id_card_count=id_card_count, face_verification=face_verification, visual_url=visual_url)

