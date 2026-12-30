# Start from a small Linux with Python installed
FROM python:3.12-slim

# Run as a normal user, not root (Hugging Face Spaces uses ID 1000)
RUN useradd -m -u 1000 user
USER user
ENV PATH=/home/user/.local/bin:$PATH
WORKDIR /home/user/app

# CPU-only PyTorch: skips the large NVIDIA libraries
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Libraries before code, so code edits don't reinstall everything
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user . .
RUN mkdir -p cache /home/user/.cache/huggingface

# Accept connections from outside the container
ENV GRADIO_SERVER_NAME=0.0.0.0
EXPOSE 7860
CMD ["python", "-m", "scripts.demo_app"]
