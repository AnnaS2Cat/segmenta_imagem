from transformers import DetrImageProcessor, DetrForObjectDetection
import torch
from PIL import Image, ImageDraw
import requests

# url = "http://images.cocodataset.org/val2017/000000039769.jpg"-ex com img web
# image = Image.open(requests.get(url, stream=True).raw)
url = "img/img-girafa.avif"
image = Image.open(url)

#modelo pronto do facebook que sabe reconhecer objetos
processor= DetrImageProcessor.from_pretrained("facebook/detr-resnet-50", revision="no_timm")
model = DetrForObjectDetection.from_pretrained("facebook/detr-resnet-50", revision="no_timm") #carrega o modelo de detecção de objetos

inputs =processor(images=image, return_tensors="pt") #converte a img para o formato que o modelo entende
outputs =model(**inputs)

target_sizes = torch.tensor([image.size[::-1]]) #ajusta o tamanho da imagem para o modelo
results = processor.post_process_object_detection(  #filtra os resultados com confiança > 90%
    outputs, 
    target_sizes=target_sizes, 
    threshold=0.9)[0]

draw = ImageDraw.Draw(image) #desenhar na imagem

for score, label, box in zip(results["scores"], results["labels"], results["boxes"]): #loop em cada objeto detectado
    box= [round(i, 2) for i in box.tolist()] #arredonda os valores da caixa
    label_name = model.config.id2label[label.item()] #pega o nome do objeto 
    print(
            f"Detected {model.config.id2label[label.item()]} with confidence "
            f"{round(score.item(), 3)} at location {box}"
        )
    draw.rectangle(box, outline="red", width=3)
    draw.text((box[0], box[1]), label_name, fill="red")
    
image.show()