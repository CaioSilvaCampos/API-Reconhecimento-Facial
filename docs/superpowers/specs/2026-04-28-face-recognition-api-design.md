# Face Recognition API — Design

**Date:** 2026-04-28  
**Stack:** Python 3.11, Django, Django REST Framework, OpenCV, SQLite  
**Context:** MVP interno, chamado por servidor NestJS (server-to-server). Sem frontend direto, sem autenticação por ora.

---

## Objetivo

API REST para cadastro e verificação facial por CPF. Dois endpoints: um registra a foto de uma pessoa, outro verifica se uma nova foto corresponde ao CPF informado.

---

## Arquitetura

```
api-open-cv/
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
├── manage.py
├── core/
│   ├── settings.py
│   └── urls.py
└── faces/
    ├── models.py       # Person(cpf, photo_path, created_at)
    ├── views.py        # RegisterView, VerifyView
    ├── serializers.py  # validação de entrada
    ├── urls.py
    └── services.py     # lógica OpenCV isolada
```

- **SQLite** em volume Docker (`/app/db/db.sqlite3`)
- **Fotos** salvas em volume Docker (`/app/media/faces/<cpf>.jpg`)
- Lógica OpenCV **isolada em `services.py`** — views não tocam em cv2 diretamente

---

## Endpoints

### `POST /api/v1/faces/register/`

Cadastra foto de uma pessoa identificada por CPF.

**Body:** `multipart/form-data`
- `cpf` (string, obrigatório)
- `photo` (arquivo de imagem, obrigatório)

**Responses:**
- `201` `{ "cpf": "...", "message": "registered" }`
- `400` `{ "error": "Face not detected" }` — Haar Cascade não encontrou face
- `409` `{ "error": "CPF already registered" }` — CPF já existe no banco

---

### `POST /api/v1/faces/verify/`

Verifica se a foto enviada corresponde ao CPF informado.

**Body:** `multipart/form-data`
- `cpf` (string, obrigatório)
- `photo` (arquivo de imagem, obrigatório)

**Responses:**
- `200` `{ "match": true/false, "confidence": 0.87 }`
- `400` `{ "error": "Face not detected" }` — face não detectada na foto enviada
- `404` `{ "error": "CPF not found" }` — CPF não cadastrado

---

## Lógica de Verificação (services.py)

1. Receber imagem em bytes
2. Detectar face com **Haar Cascade** (`haarcascade_frontalface_default.xml`)
3. Extrair região da face (ROI)
4. Converter para escala de cinza
5. Calcular **histograma** da ROI
6. Comparar com histograma da foto cadastrada via `cv2.compareHist` (método CORREL)
7. Retornar `match=True` se correlação > threshold (0.7), + score de confiança

---

## Modelo de Dados

```python
class Person(models.Model):
    cpf = models.CharField(max_length=14, unique=True)
    photo_path = models.CharField(max_length=255)
    created_at = models.DateTimeField(auto_now_add=True)
```

---

## Docker Compose

```yaml
services:
  api:
    build: .
    ports:
      - "8000:8000"
    volumes:
      - ./media:/app/media
      - ./db:/app/db
    environment:
      - DJANGO_SECRET_KEY=dev-secret-key
      - DEBUG=True
```

**Dockerfile base:** `python:3.11-slim` + `libopencv-dev` via apt + dependências pip.

---

## Dependências (requirements.txt)

```
django>=4.2
djangorestframework>=3.14
opencv-python-headless>=4.8
Pillow>=10.0
```

---

## Decisões

| Decisão | Escolha | Motivo |
|---|---|---|
| Framework REST | DRF | Padrão industria, fácil evolução |
| Banco | SQLite | Zero config, MVP |
| Face matching | Haar Cascade + histograma | Simples, só OpenCV, sem deps extras |
| Identificador | CPF | Requisito do projeto |
| Autenticação | Nenhuma (MVP) | Server-to-server interno |
