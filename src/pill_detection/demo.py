"""실제 이미지, 모델 또는 학습 결과를 사용하지 않는 데모 전용 입력."""

from types import SimpleNamespace


def synthetic_data():
    categories = [{"id": 50, "name": "가상 A"}, {"id": 10, "name": "가상 B"}]
    records = [
        {"image_id": f"demo_{i}", "width": 100, "height": 60,
         "annotations": [{"category_id": categories[i % 2]["id"],
                          "bbox": [10, 10, 20, 15]}]}
        for i in range(8)
    ]
    records.append({"image_id": "demo_invalid", "width": 100, "height": 60,
                    "annotations": [{"category_id": 50, "bbox": [-1, 0, 5, 4]}]})
    return records, categories


class DemoModel:
    """고정 가상 지표와 합성 예측을 반환한다. 가중치를 읽지 않는다."""

    def __init__(self, images, overflow):
        self.images = images
        self.overflow = overflow

    def val(self, **kwargs):
        # 데이터로 계산한 성능이 아닌 속성 연결 확인용 상수다.
        return SimpleNamespace(box=SimpleNamespace(
            mp=0.42, mr=0.37, map50=0.45, map75=0.28, map=0.23,
        ))

    def predict(self, **kwargs):
        results = []
        for index, image in enumerate(self.images):
            count = (5 if self.overflow else 2) if index == 0 else 1
            # 초과 상황을 시험하기 위해 max_det는 의도적으로 적용하지 않는다.
            candidates = [(i % 2, (9 - i) / 10, [i * 15 + 0.5, 2, i * 15 + 9, 12])
                          for i in range(count) if (9 - i) / 10 >= kwargs["conf"]]
            boxes = SimpleNamespace(cls=[c for c, _, _ in candidates],
                                    conf=[s for _, s, _ in candidates],
                                    xyxy=[b for _, _, b in candidates])
            results.append(SimpleNamespace(path=image["image_id"] + ".jpg",
                                           orig_shape=(image["height"], image["width"]),
                                           boxes=boxes))
        return results
