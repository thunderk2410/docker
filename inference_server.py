# inference_server.py
import os, io, tempfile
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, UploadFile, Header, HTTPException
from fastapi.responses import FileResponse
import tensorflow as tf
import trimesh
from skimage.transform import resize

API_KEY = os.environ.get("API_KEY", "dev_key")
MODEL_PATH = "relief_model.keras"

app = FastAPI(title="📐 2D → 3D Relief API")

print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("✅ Model loaded.")

def preprocess_image_bytes(data, size=(256, 256)):
    img = Image.open(io.BytesIO(data)).convert("L").resize(size, Image.LANCZOS)
    arr = np.array(img) / 255.0
    return arr.astype("float32")

def heightmap_to_mesh(hmap, height_scale=20.0):
    H, W = hmap.shape
    x, y = np.meshgrid(np.arange(W), np.arange(H))
    z = hmap * height_scale
    vertices = np.stack((x, y, z), axis=-1).reshape(-1, 3)
    faces = []
    for i in range(H-1):
        for j in range(W-1):
            idx = lambda a, b: a * W + b
            faces.append([idx(i,j), idx(i+1,j), idx(i,j+1)])
            faces.append([idx(i+1,j), idx(i+1,j+1), idx(i,j+1)])
    return trimesh.Trimesh(vertices=vertices, faces=np.array(faces))

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
async def predict(file: UploadFile = File(...), x_api_key: str = Header(None)):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized")

    data = await file.read()
    arr = preprocess_image_bytes(data)
    pred = model.predict(arr[None, ..., None])[0, ..., 0]

    # Downsample to keep STL small
    pred_small = resize(pred, (128, 128), anti_aliasing=True)

    mesh = heightmap_to_mesh(pred_small)
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".stl")
    tmp.close()
    mesh.export(tmp.name)
    return FileResponse(tmp.name, media_type='application/octet-stream', filename="relief.stl")
