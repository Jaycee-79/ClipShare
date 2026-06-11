import gradio as gr
import torch
import torchvision.transforms as transforms
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
from PIL import Image
import requests

# 1. Load pre-trained model safely
weights = MobileNet_V2_Weights.DEFAULT
model = mobilenet_v2(weights=weights)
model.eval()

# 2. Download standard ImageNet labels with a working URL and error handling
labels_url = "https://githubusercontent.com"
try:
    # Adding a timeout prevents the app from hanging forever if connection is slow
    labels = requests.get(labels_url, timeout=10).text.splitlines()
except Exception as e:
    print(f"Network error downloading labels ({e}). Using a generic fallback label.")
    # Safety fallback: If internet fails, it maps classes to their numeric index numbers
    labels = [f"Object Class {i}" for i in range(1000)]

# 3. Define image preprocessing pipeline
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# 4. Define prediction function
def classify_image(inp_image):
    if inp_image is None:
        return {"No image uploaded": 1.0}
    
    img = Image.fromarray(inp_image.astype('uint8'), 'RGB')
    input_tensor = preprocess(img).unsqueeze(0)
    
    with torch.no_grad():
        output = model(input_tensor)
    
    probabilities = torch.nn.functional.softmax(output[0], dim=0) # Fix index matching
    top3_prob, top3_catid = torch.topk(probabilities, 3)
    
    result = {}
    for i in range(top3_prob.size(0)):
        class_idx = int(top3_catid[i])
        if class_idx < len(labels):
            result[labels[class_idx]] = float(top3_prob[i])
        
    return result

# 5. Build Gradio UI layout
demo = gr.Interface(
    fn=classify_image,
    inputs=gr.Image(), 
    outputs=gr.Label(num_top_classes=3),
    title="AI Image Classifier",
    description="Upload any photo to see what the MobileNetV2 neural network detects!"
)

if __name__ == "__main__":
    # Bypasses local network blocks and generates a secure public link
    demo.launch(share=True, ssr_mode=False)

