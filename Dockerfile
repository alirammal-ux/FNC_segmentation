FROM python:3.12-slim
WORKDIR /app

#python stampa print all'istante non aspettando la fine dell intero processo 
ENV PYTHONUNBUFFERED=1 

# CPU-only PyTorch: much smaller than the default CUDA build
RUN pip install --no-cache-dir torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY models/ models/
COPY train/ train/
COPY evaluation/ evaluation/
COPY runs/cresunet_light/best.pt runs/cresunet_light/
COPY runs/cresunet_light/object_classifier/classifier.joblib runs/cresunet_light/object_classifier/
COPY inference/infer.py .
COPY nextflow_pipeline/bin/ bin/
RUN chmod +x /app/bin/infer_batch.py
ENV PATH="/app/bin:${PATH}"

# stabilisce quale programma parte quando avvii il container.
# quindi docker run cfos-seg equivale a eseguire python infer.py dentro /app.
CMD ["python", "infer.py"]

#Con CMD, docker run cfos-seg (senza argomenti) esegue ancora python infer.py (uso standalone preservato), ma docker run cfos-seg infer_batch.py --list ... esegue il comando del task