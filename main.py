import os
import io
import random
import base64
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse

app = FastAPI()

classes = ('airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')

def get_model():
    model = models.resnet18(weights=None)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.fc.in_features, 10)
    )
    return model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = get_model()
model.load_state_dict(torch.load('cifar_net.pth', map_location=device, weights_only=True))
model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
])

@app.post("/predict/")
async def predict_image(file: UploadFile = File(...)):
    image_data = await file.read()
    image = Image.open(io.BytesIO(image_data)).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(image_tensor)
        _, predicted = torch.max(outputs, 1)
    return {"prediction": classes[predicted[0].item()]}

@app.get("/local-samples/{class_name}")
async def get_local_samples(class_name: str):
    path = f"./cifar10_images/train/{class_name}"
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Not Found")
    all_images = os.listdir(path)
    selected_images = random.sample(all_images, min(6, len(all_images)))
    encoded_images = []
    for img_name in selected_images:
        with open(os.path.join(path, img_name), "rb") as f:
            encoded_images.append(base64.b64encode(f.read()).decode('utf-8'))
    return {"images": encoded_images}

@app.get("/", response_class=HTMLResponse)
async def main():
    buttons_html = "".join([f'<button onclick="loadFromDataset(\'{c}\')" class="px-4 py-2 bg-slate-100 hover:bg-blue-600 hover:text-white rounded-xl text-xs font-bold transition-all border border-slate-200 uppercase">{c}</button>' for c in classes])
    content = f"""
    <!DOCTYPE html>
    <html lang="ru">
    <head>
        <meta charset="UTF-8">
        <title>CIFAR-10 ResNet Explorer</title>
        <script src="https://cdn.tailwindcss.com"></script>
    </head>
    <body class="bg-slate-50 min-h-screen p-4 md:p-8 font-sans text-slate-900">
        <div class="max-w-4xl mx-auto space-y-6">
            <div class="bg-white shadow-xl rounded-3xl p-8 border border-slate-200">
                <div class="flex justify-between items-center mb-6">
                    <h1 class="text-2xl font-black text-slate-800 uppercase tracking-tighter">ResNet-18 Classifier</h1>
                    <span class="px-3 py-1 bg-green-100 text-green-700 text-[10px] font-bold rounded-full">ACCURACY: 96.17%</span>
                </div>
                <div class="flex flex-col md:flex-row items-center gap-8">
                    <div class="w-full md:w-1/2 space-y-4">
                        <input type="file" id="imageInput" class="hidden" accept="image/*" onchange="previewFile()">
                        <label for="imageInput" class="flex flex-col items-center justify-center w-full h-48 border-2 border-dashed border-slate-300 rounded-2xl cursor-pointer hover:bg-slate-50 hover:border-blue-400 transition-all overflow-hidden">
                            <img id="previewImg" class="hidden w-full h-full object-contain p-2" src="">
                            <span id="uploadPlaceholder" class="text-slate-500 font-medium text-center px-4">Загрузите фото для нейросети</span>
                        </label>
                        <button onclick="sendToAI()" id="predictBtn" class="w-full bg-blue-600 text-white py-4 rounded-2xl font-bold shadow-lg hover:bg-blue-700 active:scale-95 transition-all">ПРОВЕРИТЬ МОДЕЛЬ</button>
                    </div>
                    <div class="w-full md:w-1/2 flex flex-col items-center justify-center border-l border-slate-100 pl-0 md:pl-8">
                        <p class="text-slate-400 text-sm uppercase font-bold mb-2">Нейросеть видит:</p>
                        <div id="predictResult" class="text-5xl font-black text-blue-600 transition-all">-</div>
                    </div>
                </div>
            </div>
            <div class="bg-white shadow-xl rounded-3xl p-8 border border-slate-200">
                <h2 class="text-xl font-bold mb-4 text-center">Просмотр вашего датасета</h2>
                <div class="flex flex-wrap justify-center gap-2 mb-8">{buttons_html}</div>
                <div id="gallery" class="grid grid-cols-3 md:grid-cols-6 gap-3 min-h-[100px]">
                    <div class="col-span-full text-center text-slate-300 py-4 italic">Выберите класс, чтобы загрузить примеры</div>
                </div>
            </div>
        </div>
        <script>
            function previewFile() {{
                const preview = document.getElementById('previewImg');
                const file = document.getElementById('imageInput').files[0];
                const placeholder = document.getElementById('uploadPlaceholder');
                const reader = new FileReader();
                reader.onloadend = function () {{
                    preview.src = reader.result;
                    preview.classList.remove('hidden');
                    placeholder.classList.add('hidden');
                }}
                if (file) reader.readAsDataURL(file);
            }}
            async function sendToAI() {{
                const input = document.getElementById('imageInput');
                const btn = document.getElementById('predictBtn');
                const resDiv = document.getElementById('predictResult');
                if (!input.files[0]) return alert('Сначала выберите файл!');
                btn.innerText = 'АНАЛИЗ ВЕСОВ...';
                const formData = new FormData();
                formData.append('file', input.files[0]);
                try {{
                    const response = await fetch('/predict/', {{ method: 'POST', body: formData }});
                    const data = await response.json();
                    resDiv.innerText = data.prediction.toUpperCase();
                }} catch (e) {{
                    alert('Ошибка');
                }} finally {{
                    btn.innerText = 'ПРОВЕРИТЬ МОДЕЛЬ';
                }}
            }}
            async function loadFromDataset(className) {{
                const gallery = document.getElementById('gallery');
                gallery.innerHTML = '<div class="col-span-full text-center animate-pulse">ЧИТАЮ ДИСК...</div>';
                try {{
                    const response = await fetch('/local-samples/' + className);
                    const data = await response.json();
                    gallery.innerHTML = '';
                    data.images.forEach(base64 => {{
                        const img = document.createElement('img');
                        img.src = 'data:image/png;base64,' + base64;
                        img.className = "w-full aspect-square object-cover rounded-xl shadow-sm border-2 border-white hover:border-blue-400 hover:scale-105 transition-all cursor-pointer";
                        img.onclick = () => {{
                            document.getElementById('previewImg').src = img.src;
                            document.getElementById('previewImg').classList.remove('hidden');
                            document.getElementById('uploadPlaceholder').classList.add('hidden');
                            fetch(img.src).then(res => res.blob()).then(blob => {{
                                const file = new File([blob], "sample.png", {{ type: "image/png" }});
                                const container = new DataTransfer();
                                container.items.add(file);
                                document.getElementById('imageInput').files = container.files;
                                sendToAI();
                            }});
                        }};
                        gallery.appendChild(img);
                    }});
                }} catch (e) {{
                    gallery.innerHTML = 'Ошибка';
                }}
            }}
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=content)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)