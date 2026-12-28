"""Local inference API. Swagger UI is available at /docs."""
from threading import Lock

from .predict import Predictor


def create_app(model_dir, device="auto"):
    try:
        from fastapi import FastAPI, HTTPException
        from pydantic import BaseModel, Field
    except ImportError as exc:
        raise RuntimeError("请先安装接口依赖：pip install -e '.[api]'") from exc

    predictor = Predictor(model_dir, device)
    inference_lock = Lock()
    app = FastAPI(title="CBLUE 医疗搜索语言理解", version="0.1.0",
                  description="实习项目演示接口：输出意图或相关性标签，不生成诊疗建议。")

    class PredictionRequest(BaseModel):
        records: list[dict[str, str]] = Field(min_length=1, max_length=32)

    @app.get("/health")
    def health():
        return {"status": "ok", "task": predictor.task_key,
                "model_type": predictor.metadata["model_type"],
                "data_origin": predictor.metadata["data_origin"],
                "required_fields": list(predictor.task.fields), "labels": list(predictor.task.labels)}

    @app.post("/predict")
    def predict(request: PredictionRequest):
        if any(len(value) > 4000 for row in request.records for value in row.values()):
            raise HTTPException(status_code=422, detail="每个字段最多 4000 字符")
        try:
            with inference_lock:
                results = predictor.predict(request.records)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"task": predictor.task_key, "data_origin": predictor.metadata["data_origin"],
                "results": results}

    return app
