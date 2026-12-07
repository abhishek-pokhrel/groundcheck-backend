FROM public.ecr.aws/lambda/python:3.12

# CPU-only torch first (smaller than the default CUDA wheel). This layer rarely changes.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

ENV HF_HOME=/opt/hf NLTK_DATA=/opt/nltk_data
# Models and tokenizer data are baked in so cold starts never download anything.
# Keep this BEFORE copying app code: it rarely changes, so Docker caches it.
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); \
CrossEncoder('cross-encoder/nli-deberta-v3-small')" \
 && python -c "import nltk; nltk.download('punkt_tab', download_dir='/opt/nltk_data')"
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

COPY app/ ${LAMBDA_TASK_ROOT}/app/
CMD ["app.main.handler"]
