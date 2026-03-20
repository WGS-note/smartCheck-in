import uuid
from typing import List, Optional, Dict
import traceback
from collections import defaultdict
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue
)

from src.config import settings
from src.tools import cosine_similarity, matrix_cosine_similarity


class Store:


    def __init__(self, qdrant_url=None):

        self.qdrant_url = qdrant_url
        self.client = QdrantClient(url=qdrant_url)

        qdrant_storage_path = settings.ROOT_PATH / Path('qdrant_storage')
        qdrant_storage_path.mkdir(exist_ok=True)
        print(f"【Store】qdrant_storage_path: {qdrant_storage_path}")

        self.vectors_config = {
            "faces": VectorParams(size=512, distance=Distance.COSINE)
        }

        for vector_name, vector_config in self.vectors_config.items():
            self._init_collections(collection_name=vector_name, vectors_config=vector_config)



    def _init_collections(self, collection_name, vectors_config=None):
        """初始化集合, 不存在则创建, 存在则更新
        """

        try:
            self.client.get_collection(collection_name=collection_name)
            self.client.update_collection(collection_name=collection_name)

            print(f"【Store】Collection {collection_name} exists, qdrant_url: {self.qdrant_url}.")

        except Exception as e:
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=vectors_config,
            )
            print(f"【Store】Collection {collection_name} created, qdrant_url: {self.qdrant_url}.")



    def _generate_point_id(self, point_name):
        """用于向量入库的唯一标识, 以 uuid5 的方式进行生成, 支持存在则更新

        Args:
            point_name (str): e.g. LXTEST01_origin

        Returns:
            str: point id
        """
        return uuid.uuid5(uuid.NAMESPACE_DNS, point_name)



    def create_point(self, point_id, vector, payload):
        return PointStruct(
            id=point_id,
            vector=vector,
            payload=payload
        )



    def insert_faces_payload(self, person_id, point_name_lst, face_payload_lst, face_vector_lst, threshold=0.8):
        """单工号多张脸入库

        Args:
            person_id (str): Person ID
            point_name_lst (List[str]): point name 列表, e.g. LXTEST01_origin
            face_payload_lst (List[FacePayload]): face payload 列表
            face_vector_lst (List[List[float]]:): face vector 列表
            threshold (float, optional): 相似人脸阈值. Defaults to 0.8. Default to cosine search.
        """

        collection_name = "faces"
        self._init_collections(collection_name)

        points = []

        try:
            # 人脸入库校验
            is_safe = self._insert_faces_verification(person_id, face_vector_lst, threshold)

            if is_safe:

                for point_name, face_payload, face_vector in zip(point_name_lst, face_payload_lst, face_vector_lst):

                    points.append(
                        self.create_point(
                            point_id=self._generate_point_id(point_name),
                            vector=face_vector,
                            payload=face_payload.dict()
                        )
                    )

                self.client.upsert(
                    collection_name=collection_name,
                    points=points
                )

                print(f"【Store】person {person_id} insert completed, insert faces count: {len(face_payload_lst)}.")

        except Exception as e:
            print(f"[ERROR]【Store】person {person_id} insert failed: {e}")
            exc_traceback = traceback.format_exc()
            raise Exception(exc_traceback)



    def search_faces_payload(self, face_vector, limit=3, threshold=0.8):
        """相似人脸搜索

        Args:
            face_vector (List[floata]): query face vector, dim [512]
            limit (int, optional): 检索的最相似结果的数量. Defaults to 3.
            threshold (float, optional): 相似人脸阈值. Defaults to 0.8. Default to cosine search.

        Returns:
            List[Tuple[str, float]]: limit 个相似脸的 person id、score
        """

        collection_name = "faces"
        similar_person_lst = []

        try:
            search_results = self.client.query_points(
                collection_name=collection_name,
                query=face_vector,
                limit=limit,
                score_threshold=threshold,
                with_payload=True,
                with_vectors=False,
            ).points

            for result in search_results:
                similar_person_lst.append((result.payload["person_id"], round(result.score, 4)))

            print(f"【Store】search similar face: {similar_person_lst}.")

            return similar_person_lst

        except Exception as e:
            print(f"[ERROR]【Store】search_faces_payload failed: {e}")
            exc_traceback = traceback.format_exc()
            raise Exception(exc_traceback)



    def face_verification(self, person_ids, faces_embedding, limit=3, threshold=0.8):
        """人脸识别验证

        Args:
            person_ids (str):  person ids, 多个 ID 时以逗号分隔, e.g. "LX001,LX002"
            faces_embedding (np.ndarray): dim [B, 512]
            limit (int, optional): 检索的最相似结果的数量. Defaults to 3. 最终检索数量 ≤ limit.
            threshold (float, optional): 相似人脸阈值. Defaults to 0.8. Default to cosine search.

        Returns:
            Dict[str, bool]: person id: True or False
        """

        face_verification = {}
        recognize_ids = []

        person_ids = person_ids.split(",")
        face_count = faces_embedding.shape[0]

        print(f"【Store】person_ids: {person_ids}, 图中人脸个数: {face_count}.")

        for face_vector in faces_embedding.tolist():

            similar_person_lst = self.search_faces_payload(face_vector, limit=limit, threshold=threshold)

            # TODO: 相似人脸个数符合阈值，且都是同一人，缓存该图片。如果库里个数满足阈值，则不缓存。可以保存不同角度、光照等的人脸信息。
            best_id = self._get_cur_best_id(similar_person_lst, limit=limit, alpha=0.9)

            if best_id:
                recognize_ids.append(best_id)

        print(f"【Store】recognize_ids: {recognize_ids}.")

        for p_id in person_ids:

            if p_id in recognize_ids:
                face_verification[p_id] = True
            else:
                face_verification[p_id] = False

        return face_verification



    def _get_cur_best_id(self, similar_person_lst, limit=3, alpha=0.5):
        """在检索结果中获得最优的 person id

        当检索出多个 person id 时, 通过加权投票来平衡相似度分数和出现频次:

        $$S_final = (Sum of Scores) * (1 + alpha * (n / K))$$

        Args:
            similar_person_lst (List[Tuple[str, float]]): limit 个相似脸的 person id、score
            limit (int, optional): 检索的最相似结果的数量.
            alpha (float): 频次奖励系数。值越大，越看重 ID 出现的次数；值越小，越看重最高相似度。建议范围 [0.5, 1.0].

        Returns:
            str: person id
        """

        if not similar_person_lst:
            print(f"【Store】<_get_cur_best_id> similar_person_lst is empty.")
            return None

        unique_ids = {p_id for p_id, _ in similar_person_lst}

        if len(unique_ids) == 1:
            print(f"【Store】<_get_cur_best_id> similar_person_lst: {similar_person_lst}.")
            return next(iter(unique_ids))

        # 当检索结果中有多个 person id 时需加权'博弈'
        scores_map = defaultdict(float)
        counts_map = defaultdict(int)

        for p_id, score in similar_person_lst:
            scores_map[p_id] += score
            counts_map[p_id] += 1

        weighted_results = []
        for p_id in scores_map:
            sum_score = scores_map[p_id]
            n = counts_map[p_id]
            weighted_score = round(sum_score * (1 + alpha * (n / limit)), 4)
            weighted_results.append((p_id, weighted_score))

        weighted_results.sort(key=lambda x: x[1], reverse=True)
        best_id = weighted_results[0][0]

        print(f"【Store】<_get_cur_best_id> weighted_results: {weighted_results}, best person id: {best_id}.")

        return best_id



    def _insert_faces_verification(self, person_id, face_vector_lst, threshold=0.8):
        """人脸入库前校验(身份一致性)

        Args:
            person_id (str): Person ID
            face_vector_lst (List[List[float]]:): face vector 列表
            threshold (float, optional): 相似人脸阈值. Defaults to 0.8. Default to cosine search.

        Returns:
            bool
        """

        collection_name = "faces"

        if len(face_vector_lst) != 1:

            # 传入的图片自比对
            similarities = matrix_cosine_similarity(face_vector_lst)
            print(f"【Store】传入的图片自比对: {similarities}")

            for sim in similarities:
                if sim < threshold:
                    raise Exception(f"【Store】上传的多张照片特征差异较大(相似度:{sim:.2f}), 疑似存在非同一人图片.")

        # 与库中已有该工号的人脸特征比对
        existing_points = self.client.scroll(
            collection_name=collection_name,
            scroll_filter=Filter(
                must=[FieldCondition(key="person_id", match=MatchValue(value=person_id))]
            ),
            limit=3,
            with_vectors=True
        )[0]

        if existing_points:

            for face_vector in face_vector_lst:
                tmp_sim = []
                for exist_point in existing_points:
                    exist_vector = exist_point.vector
                    sim = cosine_similarity(face_vector, exist_vector)
                    tmp_sim.append(float(round(sim, 4)))

                    if sim < threshold:
                        raise Exception(f"【Store】上传照片与人脸库中工号 {person_id} 已有特征差异较大(相似度:{sim:.2f}), 疑似存在非同一人图片.")

                print(f"【Store】与库中已有该工号的人脸特征比对: {tmp_sim}")
        else:
            print(f"【Store】人脸库中不存在工号 {person_id} 的人脸特征, 为初次入库, files: {len(face_vector_lst)}")

        return True


    # def statistics_count(self):
    #     """统计计数

    #     Returns:
    #         face_count (int):
    #         person_id_count (int):
    #         person_face_item (Dict):
    #     """

    #     res = self.client.count(collection_name=self.collection_name)
    #     return res.count




if __name__ == '__main__':
    """
    python -m src.core.store
    """

    store = Store(qdrant_url=settings.QDRANT_URL)

    # import uuid
    # NS = uuid.NAMESPACE_DNS
    # print(uuid.uuid5(NS, "LXTEST01_origin"))
    # print(uuid.uuid5(NS, "LXTEST01_origin"))
    # print(uuid.uuid5(NS, "LX001_2"))

    store._get_cur_best_id([('LXTEST01', 0.8206), ('LXTEST01', 0.8142)], limit=3, alpha=0.9)
    # store._get_cur_best_id([('LXTEST01', 0.8206), ('LXTEST01', 0.8142), ('LXTEST03', 0.8088)], limit=3, alpha=0.9)

