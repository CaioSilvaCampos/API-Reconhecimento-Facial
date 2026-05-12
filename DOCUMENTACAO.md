# API de Reconhecimento Facial

API REST construída em **Django + Django REST Framework** para cadastro e verificação facial por CPF. Utiliza modelos de deep learning do OpenCV para detecção e reconhecimento de rostos.

---

## Stack e Dependências

| Tecnologia | Versão | Função |
|---|---|---|
| Python | 3.11+ | Linguagem base |
| Django | 4.2 | Framework web |
| Django REST Framework | 3.14 | Camada REST/JSON |
| opencv-python-headless | 4.8+ | Detecção e reconhecimento facial |
| NumPy | — | Manipulação de arrays/embeddings |
| SQLite | — | Banco de dados (via Django ORM) |
| Gunicorn | 21+ | Servidor WSGI (Docker) |

---

## Endpoints

### `POST /api/v1/faces/register/`

Cadastra o rosto de uma pessoa associado a um CPF.

**Body (multipart/form-data):**
| Campo | Tipo | Descrição |
|---|---|---|
| `cpf` | string | CPF em qualquer formato — aceita `12345678900`, `123.456.789-00`, etc. Apenas os 11 dígitos importam. |
| `photo` | arquivo | Imagem do rosto (JPG, PNG, etc.) |

**Respostas:**
| Status | Body | Quando |
|---|---|---|
| `201` | `{ "cpf": "...", "message": "registered" }` | Cadastro realizado |
| `400` | `{ "error": "Face not detected" }` | Nenhum rosto detectado na foto |
| `409` | `{ "error": "CPF already registered" }` | CPF já cadastrado |
| `400` | erros de validação | Campos ausentes ou inválidos |

---

### `POST /api/v1/faces/verify/`

Verifica se a foto enviada corresponde ao rosto cadastrado para o CPF informado.

**Body (multipart/form-data):**
| Campo | Tipo | Descrição |
|---|---|---|
| `cpf` | string | CPF da pessoa a verificar |
| `photo` | arquivo | Nova foto para comparação |

**Respostas:**
| Status | Body | Quando |
|---|---|---|
| `200` | `{ "match": true/false, "confidence": 0.87 }` | Comparação realizada |
| `404` | `{ "error": "CPF not found" }` | CPF não cadastrado |
| `400` | `{ "error": "Face not detected" }` | Nenhum rosto na foto enviada |

---

## Fluxo Completo

### Cadastro (register)

```
Cliente envia CPF + foto
        │
        ▼
Serializer valida campos
(CPF normalizado para 11 dígitos)
        │
        ▼
Verifica se CPF já existe no banco
        │
        ▼
get_face_embedding(foto)
  ├── YuNet detecta rosto na imagem
  ├── Seleciona rosto de maior confiança
  ├── SFace alinha e recorta o rosto (landmarks)
  └── SFace extrai embedding (vetor 128 números)
        │
        ▼
Salva foto em  media/faces/{cpf}.jpg
Salva embedding em  media/faces/{cpf}.npy
Salva registro no banco (CPF + path da foto)
        │
        ▼
Retorna 201
```

### Verificação (verify)

```
Cliente envia CPF + nova foto
        │
        ▼
Serializer valida campos
        │
        ▼
Busca CPF no banco → 404 se não existe
        │
        ▼
get_face_embedding(nova foto)
  └── mesmo pipeline: YuNet → SFace → vetor 128-d
        │
        ▼
Carrega embedding cadastrado de media/faces/{cpf}.npy
        │
        ▼
faces_match(embedding_novo, embedding_cadastrado)
  └── cosine similarity via SFace
        │
        ▼
Retorna { match: bool, confidence: float }
```

---

## Como Funciona o Reconhecimento Facial (OpenCV)

### 1. Detecção — YuNet (`face_detection_yunet_2023mar.onnx`)

YuNet é uma rede neural leve treinada para detectar rostos em imagens. Ela retorna:
- **Bounding box** (x, y, largura, altura) de cada rosto encontrado
- **5 landmarks faciais** (olhos, nariz, cantos da boca) — usados para alinhamento
- **Score de confiança** (0 a 1)

Quando há múltiplos rostos na foto, a API seleciona automaticamente o de **maior score de confiança**.

**Parâmetros configurados:**
| Parâmetro | Valor | Significado |
|---|---|---|
| `score_threshold` | `0.7` | Ignora detecções com confiança < 70% |
| `nms_threshold` | `0.3` | Remove detecções sobrepostas (Non-Maximum Suppression) |
| `top_k` | `5000` | Máximo de candidatos antes do NMS |

---

### 2. Alinhamento e Extração — SFace (`face_recognition_sface_2021dec.onnx`)

Após detectar o rosto, o SFace:

1. **Alinha o rosto** (`alignCrop`) usando os 5 landmarks do YuNet — padroniza a posição dos olhos, nariz e boca. Isso é essencial: sem alinhamento, a mesma pessoa com cabeça levemente inclinada pode gerar embeddings muito diferentes.

2. **Extrai o embedding** (`feature`) — processa o rosto alinhado e gera um **vetor de 128 números** (float32). Esse vetor é a "impressão digital" do rosto.

O embedding é salvo em disco como arquivo `.npy` (formato NumPy binário) no cadastro, e carregado na verificação. Isso evita re-processar a foto cadastrada a cada verificação.

---

### 3. Comparação — Cosine Similarity

```python
score = recognizer.match(emb1, emb2, cv2.FaceRecognizerSF_FR_COSINE)
```

A **similaridade de cosseno** mede o ângulo entre dois vetores no espaço 128-dimensional:
- `1.0` → vetores idênticos (mesma pessoa, mesma foto)
- `0.0` → sem relação
- Valores negativos → vetores opostos

**Threshold padrão: `0.363`** — valor recomendado pelos autores do SFace. Scores acima disso indicam mesma pessoa.

A API retorna:
```json
{
  "match": true,
  "confidence": 0.72
}
```

O `confidence` é o score bruto da similaridade de cosseno (0 a 1), arredondado em 4 casas decimais.

---

## Normalização do CPF

O CPF é normalizado antes de qualquer operação: todos os caracteres não-numéricos são removidos e é validado que restam exatamente 11 dígitos.

```
"123.456.789-00"  →  "12345678900"
"123 456 789 00"  →  "12345678900"
"12345678900"     →  "12345678900"
```

O CPF normalizado é usado como nome do arquivo (`12345678900.jpg`, `12345678900.npy`) e como chave única no banco.

---

## Arquivos Gerados por CPF

Para cada CPF cadastrado são criados dois arquivos em `media/faces/`:

| Arquivo | Conteúdo |
|---|---|
| `{cpf}.jpg` | Foto original enviada no cadastro |
| `{cpf}.npy` | Embedding 128-d em formato NumPy binário |

---

## Estrutura do Projeto

```
faces/
├── models/
│   ├── face_detection_yunet_2023mar.onnx   # modelo YuNet
│   └── face_recognition_sface_2021dec.onnx # modelo SFace
├── services.py      # lógica OpenCV (detecção, embedding, comparação)
├── views.py         # endpoints REST
├── serializers.py   # validação de entrada + normalização CPF
├── models.py        # Person(cpf, photo_path, created_at)
└── urls.py          # rotas
```
