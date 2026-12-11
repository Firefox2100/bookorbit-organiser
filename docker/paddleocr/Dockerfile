FROM paddlepaddle/paddle:3.2.1-gpu-cuda11.8-cudnn8.9

RUN python -m pip install --no-cache-dir \
    --index-url https://pypi.org/simple \
    "paddleocr[doc-parser]>=3.4,<4"

COPY docker/paddleocr/worker.py /opt/bookorbit-ocr/worker.py
ENTRYPOINT ["python", "/opt/bookorbit-ocr/worker.py"]
