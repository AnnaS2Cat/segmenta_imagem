import gradio as gr
from transformers import pipeline, ViTImageProcessor, ViTForImageClassification
from transformers import DetrImageProcessor, DetrForObjectDetection
from PIL import Image, ImageDraw
import torch
import time

#modelos
remove_bg_model = pipeline("image-segmentation", model="briaai/RMBG-1.4", trust_remote_code=True)
caption_model = pipeline("image-to-text", model="nlpconnect/vit-gpt2-image-captioning")

processor_cls = ViTImageProcessor.from_pretrained('google/vit-base-patch16-224')
model_cls = ViTForImageClassification.from_pretrained('google/vit-base-patch16-224')

processor_det = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50", revision="no_timm")
model_det = DetrForObjectDetection.from_pretrained("facebook/detr-resnet-50", revision="no_timm")

#funções
def remove_background(img):
    time.sleep(0.5)
    return remove_bg_model(img), "✅ Fundo removido!"

def classify_image(img):
    time.sleep(0.5)
    inputs = processor_cls(images=img, return_tensors="pt")
    outputs = model_cls(**inputs)
    logits = outputs.logits
    predicted_class_idx = logits.argmax(-1).item()
    return model_cls.config.id2label[predicted_class_idx], "✅ Classificação concluída!"

def detect_objects(img):
    time.sleep(0.5)
    inputs = processor_det(images=img, return_tensors="pt")
    outputs = model_det(**inputs)
    target_sizes = torch.tensor([img.size[::-1]])
    results = processor_det.post_process_object_detection(
        outputs, target_sizes=target_sizes, threshold=0.9
    )[0]

    draw= ImageDraw.Draw(img)

    for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
        box = [round(i, 2) for i in box.tolist()]
        label_name = model_det.config.id2label[label.item()]
        draw.rectangle(box, outline="red", width=3)
        draw.text((box[0], box[1]), label_name, fill="red")

    return img, "✅Objetos detectados!"

def generate_caption(img):
    time.sleep(0.5)
    result = caption_model(img)
    return result[0]["generated_text"], "✅Descrição gerada!"

#css
custom_css= """
body {
    background: linear-gradient(135deg, #0f172a, #1e293b);
}

.gr-button {
    border-radius: 12px !important;
    font-weight: bold;
    transition: all 0.2s ease;
}

.gr-button:hover {
    transform: scale(1.03);
}

.status-box {
    text-align: center;
    font-weight: bold;
    margin-top: 10px;
}
"""

with gr.Blocks(css=custom_css, theme=gr.themes.Soft()) as app:

    gr.Markdown("""
    # 🤖 Vision AI Studio 
    ### Ferramenta inteligente para análise de imagens
    """)

    img_input =gr.Image(type="pil", label="📤 Envie sua imagem", height=300)

    with gr.Tabs():
        with gr.Tab("🧽 Remover fundo"):
            btn1 = gr.Button("✨ Processar")
            out1 = gr.Image()
            status1 = gr.Markdown("", elem_classes="status-box")

            btn1.click(remove_background, inputs=img_input, outputs=[out1, status1])

        with gr.Tab("🏷️ Classificação"):
            btn2 = gr.Button("🔍 Classificar")
            out2 = gr.Textbox(label="Resultado")
            status2 = gr.Markdown("", elem_classes="status-box")

            btn2.click(classify_image, inputs=img_input, outputs=[out2, status2])

        with gr.Tab("📦 Detecção"):
            btn3 = gr.Button("📸 Detectar Objetos")
            out3 = gr.Image()
            status3 = gr.Markdown("", elem_classes="status-box")

            btn3.click(detect_objects, inputs=img_input, outputs=[out3, status3])

        with gr.Tab("📝 Descrição"):
            btn4 = gr.Button("💬 Gerar descrição")
            out4 = gr.Textbox(label="Legenda da imagem")
            status4 = gr.Markdown("", elem_classes="status-box")

            btn4.click(generate_caption, inputs=img_input, outputs=[out4, status4])

    gr.Markdown("---")
    gr.Markdown("Desenvolvido com Transformers + Gradio")

if __name__ == "__main__":
    app.launch(share=True)