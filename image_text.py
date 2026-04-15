from transformers import pipeline
image_to_text = pipeline("image-to-text", model="nlpconnect/vit-gpt2-image-captioning")
text= image_to_text("img/img-vaca.jpg")
print(text)