# Segmenta Imagem

Aplicação em Python para **segmentação e análise de imagens** com modelos de visão computacional. O projeto remove o fundo de imagens usando o modelo [`briaai/RMBG-1.4`](https://huggingface.co/briaai/RMBG-1.4) e reúne módulos extras para classificar imagens, detectar objetos e trabalhar com texto em imagens.

Projeto desenvolvido para estudos de visão computacional e IA aplicada.

---

## Funcionalidades

- **Segmentação / remoção de fundo:** isola o objeto principal da imagem com o modelo RMBG-1.4.
- **Classificação de imagens:** identifica a categoria do que aparece na imagem.
- **Detecção de objetos:** localiza objetos presentes na imagem.
- **Texto em imagens:** módulo dedicado a texto associado à imagem.
- **Aplicação final e protótipo:** `app_oficial.py` é a versão final; `app_prototipo.py` guarda a primeira versão, usada para testar as ideias.

<!-- CONFIRMAR: ajuste a descrição de classificação, detecção e texto em imagens conforme o que cada script realmente faz. -->

---

## Tecnologias utilizadas

- Python
- Hugging Face (modelo `briaai/RMBG-1.4`)
- Bibliotecas listadas em `requirements.txt`

---

## Estrutura do projeto

```
segmenta_imagem/
│
├── img/                  # imagens de exemplo
├── app_oficial.py        # aplicação final
├── app_prototipo.py      # protótipo inicial
├── segmenta_img.py       # segmentação / remoção de fundo
├── classify_image.py     # classificação de imagens
├── detect_object.py      # detecção de objetos
├── image_text.py         # texto em imagens
├── requirements.txt      # dependências
└── README.md
```

---

## 🚀 Como rodar o projeto

### 1. Clone o repositório

```bash
git clone https://github.com/AnnaS2Cat/segmenta_imagem.git
cd segmenta_imagem
```

### 2. Crie e ative o ambiente virtual

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

>  Recomendado usar **Python 3.10 a 3.12**. Em versões mais recentes (como a 3.13), algumas dependências de IA, como o `tokenizers`, podem falhar na instalação.

### 3. Instale as dependências

```bash
pip install -r requirements.txt
```

### 4. Execute

```bash
python app_oficial.py
```

<!-- CONFIRMAR: se o app usar Streamlit, troque o comando por: streamlit run app_oficial.py -->

Na primeira execução, o modelo RMBG-1.4 é baixado automaticamente do Hugging Face, então é necessária conexão com a internet.

---

## Exemplo de uso

Coloque suas imagens na pasta `img/` e execute a aplicação para ver o resultado da segmentação.

<!-- Dica: adicione aqui um print "antes e depois" de uma imagem processada, ex.: ![Exemplo](img/exemplo.png) -->

---

## Observações

- Não suba arquivos `.env` ou chaves de API para o GitHub (mantenha-os no `.gitignore`).
- O ambiente virtual (`.venv`) não deve ser versionado nem renomeado de pasta, pois os caminhos internos quebram.

---

## 👩‍💻 Autora

**Anna Karolina Alves** — [@AnnaS2Cat](https://github.com/AnnaS2Cat)
