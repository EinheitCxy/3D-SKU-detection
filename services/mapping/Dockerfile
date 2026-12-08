FROM harbor-cn.lingmouai.com/alg/sku-classifier-base:0.0.4

WORKDIR /app

RUN find /app -mindepth 1 -maxdepth 1 -exec rm -rf {} +

COPY --from=venv . /app/.venv/
COPY --from=da3_model . /opt/models/da3/
COPY --from=promptda_model model.ckpt /opt/models/promptda/model.ckpt
COPY --from=sam3_checkpoint sam3.1_multiplex.pt /app/sam31/checkpoints/sam3.1_multiplex.pt
COPY --from=app main.py config.yaml da3_defaults.py /app/
COPY --from=app src /app/src
COPY --from=app utils /app/utils
COPY --from=app services /app/services
COPY --from=app scripts/3d/scanner /app/scripts/3d/scanner
COPY --from=app PromptDA /app/PromptDA
COPY --from=app Depth-Anything-3/src /app/Depth-Anything-3/src
COPY --from=app sam31/sam3 /app/sam31/sam3

RUN --mount=type=bind,from=system_debs,target=/tmp/system-debs,ro \
    dpkg -i /tmp/system-debs/*.deb \
    && test -z "$(dpkg --audit)" \
    && rm -rf /var/lib/apt/lists/* /var/cache/apt/archives/*

ENV PATH=/app/.venv/bin:$PATH \
    PYTHONPATH=/app:/app/Depth-Anything-3/src:/app/sam31:/app/PromptDA \
    DA3_VENV_PYTHON=/app/.venv/bin/python \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    DA3_MODEL_PATH=/opt/models/da3/snapshots/b2359bdf726fb44ef62acca04d629dcf158053e7 \
    PROMPTDA_REPO=/app/PromptDA \
    PROMPTDA_MODEL_PATH=/opt/models/promptda/model.ckpt

RUN /app/.venv/bin/python -B -c \
    "import bson, cv2, fastapi, numpy, qcloud_cos, torch, torchvision; from services.mapping.api import app; from src.surfel_delivery import export_scene_surfel; from huggingface_hub import hf_hub_download; from promptda.promptda import PromptDA; from xformers.ops import memory_efficient_attention, unbind, fmha, scaled_index_add, index_select_cat, SwiGLU"

EXPOSE 80

CMD ["/app/.venv/bin/python", "-m", "uvicorn", "services.mapping.api:app", "--host", "0.0.0.0", "--port", "80", "--workers", "1"]
